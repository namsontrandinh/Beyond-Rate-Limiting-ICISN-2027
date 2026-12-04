/*
 * Controlled version of the GC metastability testbed.
 *
 * Derived from GCMetastability.java by Huang et al., "Metastable Failures in the Wild"
 * (OSDI 2022), https://github.com/lexiangh/Metastability, Apache License 2.0 (see ../original/LICENSE).
 * The per-task work (allocate 65536 x int[2], then sleep 100 ms) is kept IDENTICAL to the original.
 *
 * Added:
 *  - client with timeout d, max retries K, backoff b (retries are new attempts with
 *    request_id / attempt_index); original requests follow a seeded Poisson process
 *  - admission: token bucket with rate lambda and depth bucket_s seconds (excess -> reject)
 *  - queue: own deques (original / retry) served by `threads` worker threads with policy
 *    FIFO | ORIG | LIFO; attempts older than theta are dropped when taken AND by a sweep every 100 ms
 *  - event log in the shared schema: attempt_id,request_id,attempt_index,t,type
 *  - triggers: load spike (rate trig_mult x base for trig_dur) or client stall (originals
 *    withheld during the window and sent at its end, like Huang's trigger)
 * Fixed configurations only; no learned policy runs inside the JVM.
 *
 * Usage: java GCMetastabilityCtl key=value ...   (see Params for keys and defaults)
 */

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicIntegerArray;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

public class GCMetastabilityCtl {

    // ------------------------------------------------------------------ parameters
    static final class Params {
        double baseRps = 150, T = 300, trigStart = 60, trigDur = 10, trigMult = 1.5;
        boolean stall = false;
        double d = 1.0, backoff = 0.0, bucketS = 1.0;   // 1 s decided 01/12 (0.1 = ablation)
        double ctlOn = 0;   // protocol E: controls (lambda, theta, policy) act only from this time (s); before: B0
        int K = 1, threads = 100;
        double lambda = Double.POSITIVE_INFINITY, theta = Double.POSITIVE_INFINITY;
        // two-phase reference (mdp.md 8): lambda = brakeLambda for brakeS seconds from ctl_on, then `lambda`
        double brakeLambda = Double.POSITIVE_INFINITY, brakeS = 0;
        String policy = "FIFO";
        long seed = 1;
        String out = "events.csv";

        Params(String[] args) {
            Map<String, String> m = new HashMap<>();
            for (String a : args) {
                int i = a.indexOf('=');
                if (i < 0) throw new IllegalArgumentException("expected key=value: " + a);
                m.put(a.substring(0, i), a.substring(i + 1));
            }
            baseRps = num(m, "base_rps", baseRps); T = num(m, "T", T);
            trigStart = num(m, "trig_start", trigStart); trigDur = num(m, "trig_dur", trigDur);
            trigMult = num(m, "trig_mult", trigMult);
            stall = Boolean.parseBoolean(m.getOrDefault("stall", "false"));
            d = num(m, "d", d); K = (int) num(m, "K", K); backoff = num(m, "backoff", backoff);
            lambda = num(m, "lambda", lambda); theta = num(m, "theta", theta);
            bucketS = num(m, "bucket_s", bucketS);
            brakeLambda = num(m, "brake_lambda", brakeLambda); brakeS = num(m, "brake_s", brakeS);
            ctlOn = num(m, "ctl_on", ctlOn);
            policy = m.getOrDefault("policy", policy).toUpperCase(Locale.ROOT);
            threads = (int) num(m, "threads", threads);
            seed = (long) num(m, "seed", seed);
            out = m.getOrDefault("out", out);
            if (!policy.equals("FIFO") && !policy.equals("ORIG") && !policy.equals("LIFO"))
                throw new IllegalArgumentException("policy must be FIFO|ORIG|LIFO");
        }

        static double num(Map<String, String> m, String k, double def) {
            String v = m.get(k);
            if (v == null) return def;
            if (v.equalsIgnoreCase("inf")) return Double.POSITIVE_INFINITY;
            return Double.parseDouble(v);
        }

        double tail() { return (K + 1) * (d + backoff); }

        double rate(double t) {   // original-request rate at time t (spike trigger)
            if (!stall && t >= trigStart && t < trigStart + trigDur) return baseRps * trigMult;
            return baseRps;
        }

        String describe() {
            return String.format(Locale.ROOT,
                "base_rps=%s T=%s trig_start=%s trig_dur=%s trig_mult=%s stall=%s d=%s K=%d backoff=%s "
                + "lambda=%s theta=%s policy=%s bucket_s=%s ctl_on=%s threads=%d seed=%d",
                baseRps, T, trigStart, trigDur, trigMult, stall, d, K, backoff, lambda, theta,
                policy, bucketS, ctlOn, threads, seed)
                + String.format(Locale.ROOT, " brake_lambda=%s brake_s=%s", brakeLambda, brakeS);
        }
    }

    // ------------------------------------------------------------------ attempt store
    // Preallocated primitive arrays (like Huang's Result[]), so logging adds no per-event garbage.
    static final int ST_NEW = 0, ST_QUEUED = 1, ST_RUNNING = 2, ST_DONE = 3, ST_DROPPED = 4, ST_REJECTED = 5;
    static int cap;
    static int[] aReq, aK;
    static long[] tArrive, tReject, tDrop, tStart, tComplete;   // ns since t0, -1 = none
    static AtomicIntegerArray state;
    static final AtomicInteger nAttempts = new AtomicInteger();
    static long t0;
    static Params P;

    static long now() { return System.nanoTime() - t0; }
    static long ns(double s) { return Double.isInfinite(s) ? Long.MAX_VALUE : (long) (s * 1e9); }

    static int newAttempt(int req, int k) {
        int a = nAttempts.getAndIncrement();
        if (a >= cap) throw new IllegalStateException("attempt capacity exceeded: " + cap);
        aReq[a] = req; aK[a] = k;
        return a;
    }

    // ------------------------------------------------------------------ server
    static final ReentrantLock qLock = new ReentrantLock();
    static final Condition notEmpty = qLock.newCondition();
    static final ArrayDeque<Integer> qOrig = new ArrayDeque<>(), qRetry = new ArrayDeque<>();
    static double tokens; static long tokT;
    static volatile boolean running = true;
    static final LinkedBlockingQueue<Integer> failedNow = new LinkedBlockingQueue<>();  // rejects -> client

    /** Called by the client thread when an attempt reaches the server. */
    static void arrive(int a) {
        long t = now();
        tArrive[a] = t;
        double lam = lamAt(t);
        if (!ctlActive(t)) { tokT = t; tokens = Math.max(1.0, lamAt(ns(P.ctlOn)) * P.bucketS); }   // bucket full at switch-on
        else if (!Double.isInfinite(lam)) {
            double capT = Math.max(1.0, lam * P.bucketS);
            tokens = Math.min(capT, tokens + lam * (t - tokT) / 1e9);
            tokT = t;
            if (tokens < 1.0) {
                tReject[a] = t;
                state.set(a, ST_REJECTED);
                failedNow.add(a);
                return;
            }
            tokens -= 1.0;
        }
        state.set(a, ST_QUEUED);
        qLock.lock();
        try {
            (aK[a] == 0 ? qOrig : qRetry).addLast(a);
            notEmpty.signal();
        } finally { qLock.unlock(); }
    }

    static boolean ctlActive(long t) { return t >= ns(P.ctlOn); }
    /** Rate limit in force at time t (control active): brake_lambda during [ctl_on, ctl_on + brake_s), else lambda. */
    static double lamAt(long t) { return (P.brakeS > 0 && t < ns(P.ctlOn + P.brakeS)) ? P.brakeLambda : P.lambda; }

    static Integer popNext() {   // caller holds qLock; both deques are in arrival order
        switch (ctlActive(now()) ? P.policy : "FIFO") {
            case "ORIG":
                return !qOrig.isEmpty() ? qOrig.pollFirst() : qRetry.pollFirst();
            case "FIFO":
                if (!qOrig.isEmpty() && (qRetry.isEmpty() || tArrive[qOrig.peekFirst()] <= tArrive[qRetry.peekFirst()]))
                    return qOrig.pollFirst();
                return qRetry.pollFirst();
            default: // LIFO
                if (!qOrig.isEmpty() && (qRetry.isEmpty() || tArrive[qOrig.peekLast()] >= tArrive[qRetry.peekLast()]))
                    return qOrig.pollLast();
                return qRetry.pollLast();
        }
    }

    static void drop(int a, long t) {
        tDrop[a] = t;
        state.set(a, ST_DROPPED);
    }

    static final class Worker implements Runnable {
        public void run() {
            long thetaNs = ns(P.theta);
            while (running) {
                int a;
                qLock.lock();
                try {
                    while (running && qOrig.isEmpty() && qRetry.isEmpty())
                        notEmpty.await(50, TimeUnit.MILLISECONDS);
                    if (!running) return;
                    a = popNext();
                } catch (InterruptedException e) {
                    return;
                } finally { qLock.unlock(); }
                long t = now();
                if (ctlActive(t) && t - tArrive[a] > thetaNs) { drop(a, t); continue; }
                state.set(a, ST_RUNNING);
                tStart[a] = t;
                doWork();
                tComplete[a] = now();
                state.set(a, ST_DONE);
            }
        }
    }

    static volatile int sink;

    /** Identical to the body of Huang's Task.run(): ~0.5 MB nominal (about 1.8 MB real) + sleep 100 ms. */
    static void doWork() {
        int[][] intArray = new int[256 * 256][];
        for (int i = 0; i < 256 * 256; i++) {
            intArray[i] = new int[2];
            for (int j = 0; j < 2; j++) intArray[i][j] = i;
        }
        try { Thread.sleep(100); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
        sink = intArray[0][0];
    }

    static void sweep(ArrayDeque<Integer> q, long t, long thetaNs) {   // caller holds qLock
        while (!q.isEmpty() && t - tArrive[q.peekFirst()] > thetaNs) drop(q.pollFirst(), t);
    }

    static final class Sweeper implements Runnable {
        public void run() {
            if (Double.isInfinite(P.theta)) return;
            long thetaNs = ns(P.theta);
            while (running) {
                try { Thread.sleep(100); } catch (InterruptedException e) { return; }
                long t = now();
                if (!ctlActive(t)) continue;
                qLock.lock();
                try {
                    sweep(qOrig, t, thetaNs);
                    sweep(qRetry, t, thetaNs);
                } finally { qLock.unlock(); }
            }
        }
    }

    // ------------------------------------------------------------------ client
    // Client events: send attempt (k, req) at time; check timeout of attempt at time.
    static final class Ev implements Comparable<Ev> {
        final long t; final int kind; final int x; final int y;   // kind 0: send(req=x,k=y); 1: timeout(a=x)
        Ev(long t, int kind, int x, int y) { this.t = t; this.kind = kind; this.x = x; this.y = y; }
        public int compareTo(Ev o) { return Long.compare(t, o.t); }
    }

    static boolean[] failedSeen;
    static boolean[] reqOk;

    static void clientFail(int a, long t, PriorityQueue<Ev> pq) {
        if (failedSeen[a]) return;
        failedSeen[a] = true;
        int k = aK[a];
        if (k < P.K && !reqOk[aReq[a]]) pq.add(new Ev(t + ns(P.backoff), 0, aReq[a], k + 1));
    }

    static void send(int req, int k, PriorityQueue<Ev> pq) {
        int a = newAttempt(req, k);
        arrive(a);
        if (state.get(a) != ST_REJECTED) pq.add(new Ev(tArrive[a] + ns(P.d), 1, a, 0));
    }

    static long[] originalTimes(Random rnd) {
        // piecewise Poisson by thinning-free segment sampling, in ns; stall: withheld until window end
        java.util.ArrayList<Long> out = new java.util.ArrayList<>();
        double t = 0;
        while (true) {
            double r = P.rate(t);
            t += -Math.log(1 - rnd.nextDouble()) / r;
            if (t >= P.T) break;
            double ts = t;
            if (P.stall && ts >= P.trigStart && ts < P.trigStart + P.trigDur) ts = P.trigStart + P.trigDur;
            out.add(ns(ts));
        }
        long[] arr = new long[out.size()];
        for (int i = 0; i < arr.length; i++) arr[i] = out.get(i);
        java.util.Arrays.sort(arr);
        return arr;
    }

    static void runClient(long[] orig) throws InterruptedException {
        PriorityQueue<Ev> pq = new PriorityQueue<>();
        long end = ns(P.T + P.tail());
        int oi = 0;
        while (true) {
            // client-visible failures that are known immediately (rejects)
            Integer f;
            while ((f = failedNow.poll()) != null) clientFail(f, now(), pq);
            long t = now();
            if (t >= end) break;
            long next = end;
            if (oi < orig.length) next = Math.min(next, orig[oi]);
            if (!pq.isEmpty()) next = Math.min(next, pq.peek().t);
            if (next > t) {
                f = failedNow.poll(Math.max(0, next - t), TimeUnit.NANOSECONDS);
                if (f != null) clientFail(f, now(), pq);
                continue;
            }
            if (oi < orig.length && orig[oi] <= next) {
                send(oi, 0, pq);   // request_id = index of the original request
                oi++;
                continue;
            }
            Ev e = pq.poll();
            if (e.kind == 0) {
                send(e.x, e.y, pq);
            } else {   // timeout check
                int a = e.x;
                if (state.get(a) == ST_DONE && tComplete[a] - tArrive[a] <= ns(P.d)) reqOk[aReq[a]] = true;
                else clientFail(a, e.t, pq);
            }
            // successes that complete before their timeout are marked when the timeout fires
        }
    }

    // ------------------------------------------------------------------ main
    public static void main(String[] args) throws Exception {
        P = new Params(args);
        Random rnd = new Random(P.seed);
        long[] orig = originalTimes(rnd);
        int nOrig = orig.length;
        cap = (int) Math.min(Integer.MAX_VALUE - 8, (long) nOrig * (P.K + 1) + 16);
        aReq = new int[cap]; aK = new int[cap];
        tArrive = new long[cap]; tReject = new long[cap]; tDrop = new long[cap];
        tStart = new long[cap]; tComplete = new long[cap];
        java.util.Arrays.fill(tReject, -1); java.util.Arrays.fill(tDrop, -1);
        java.util.Arrays.fill(tStart, -1); java.util.Arrays.fill(tComplete, -1);
        state = new AtomicIntegerArray(cap);
        failedSeen = new boolean[cap];
        reqOk = new boolean[nOrig];
        System.out.println("params: " + P.describe() + " n_orig=" + nOrig);

        Thread.sleep(2000);   // JVM warm-up padding, as in the original
        t0 = System.nanoTime();
        tokT = 0;
        tokens = Double.isInfinite(lamAt(0)) ? 0 : Math.max(1.0, lamAt(0) * P.bucketS);
        Thread[] ws = new Thread[P.threads];
        for (int i = 0; i < ws.length; i++) { ws[i] = new Thread(new Worker(), "w" + i); ws[i].setDaemon(true); ws[i].start(); }
        Thread sw = new Thread(new Sweeper(), "sweeper"); sw.setDaemon(true); sw.start();

        runClient(orig);
        running = false;
        long tEnd = now();
        int n = nAttempts.get();
        System.out.println("attempts=" + n + " end_s=" + tEnd / 1e9);
        writeLog(n);
    }

    static void writeLog(int n) throws IOException {
        try (BufferedWriter w = new BufferedWriter(new FileWriter(P.out), 1 << 20)) {
            w.write("attempt_id,request_id,attempt_index,t,type\n");
            for (int a = 0; a < n; a++) {
                if (tArrive[a] == 0 && state.get(a) == ST_NEW) continue;
                String pre = a + "," + aReq[a] + "," + aK[a] + ",";
                line(w, pre, tArrive[a], "arrive");
                if (tReject[a] >= 0) { line(w, pre, tReject[a], "reject"); continue; }
                line(w, pre, tArrive[a], "admit");
                if (tDrop[a] >= 0) { line(w, pre, tDrop[a], "drop"); continue; }
                if (tStart[a] >= 0) line(w, pre, tStart[a], "start");
                if (tComplete[a] >= 0) line(w, pre, tComplete[a], "complete");
            }
        }
    }

    static void line(BufferedWriter w, String pre, long tns, String typ) throws IOException {
        w.write(pre);
        w.write(String.format(Locale.ROOT, "%.6f", tns / 1e9));
        w.write(',');
        w.write(typ);
        w.write('\n');
    }
}
