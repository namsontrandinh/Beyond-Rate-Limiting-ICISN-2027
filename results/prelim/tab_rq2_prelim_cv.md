# RQ2: B4 (cố định tốt nhất trên train) so với B5 (oracle theo kịch bản), 3 seed

B1 = `lam0.9_thinf_FIFO`; B4 = `lam0.9_thinf_FIFO`

| Kịch bản | B5 | G(B5) | G(B4) | G(B4)/G(B5) | G(B1) | p(B4 vs B5) |
|---|---|---|---|---|---|---|
| S1 | `lam0.9_thinf_FIFO` | 177.2 ± 0.4 | 177.2 ± 0.4 | 1.000 | 177.2 ± 0.4 | 1 |
| S2 | `lam0.9_thinf_FIFO` | 178.0 ± 0.6 | 178.0 ± 0.6 | 1.000 | 178.0 ± 0.6 | 1 |
| S3 | `lam0.9_thinf_FIFO` | 177.0 ± 0.5 | 177.0 ± 0.5 | 1.000 | 177.0 ± 0.5 | 1 |
| S4 | `lam1.1_thinf_FIFO` | 178.9 ± 0.5 | 177.2 ± 0.5 | 0.991 | 177.2 ± 0.5 | 0.1 |
| S6 | `laminf_th0.5_LIFO` | 170.8 ± 0.7 | 170.2 ± 0.6 | 0.996 | 170.2 ± 0.6 | 0.7 |
| S5 (test) | `lam0.9_thinf_FIFO` | 178.1 ± 0.7 | 178.1 ± 0.7 | 1.000 | 178.1 ± 0.7 | 1 |
