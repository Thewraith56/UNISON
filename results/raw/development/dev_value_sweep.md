## Development sweep for noise variance / memory time / sub-goal margin
(20 development episodes x 8 agents per setting)

| Setting | Success | Collided | Timed out | SPL | Steps |
|---|---|---|---|---|---|
| REF (0.3, forget 0.9, d0.05) | 0.994 | 1 | 0 | 0.909 | 151.7 |
| fit 0.0176, tau1, d0.05 | 0.938 | 9 | 1 | 0.860 | 152.2 |
| fit 0.0176, tau1, d0 | 0.931 | 9 | 2 | 0.855 | 157.2 |
| fit 0.0176, tau3, d0.05 | 0.887 | 16 | 2 | 0.824 | 150.6 |
| fit 0.0176, tau3, d0 | 0.869 | 19 | 2 | 0.809 | 148.4 |
| 0.3, tau1, d0.05 | 0.994 | 1 | 0 | 0.911 | 151.0 |
| 0.3, tau1, d0 | 0.969 | 3 | 2 | 0.890 | 160.2 |
| 0.3, tau3, d0.05 | 0.931 | 11 | 0 | 0.859 | 146.2 |
| 0.3, tau3, d0 | 0.925 | 8 | 4 | 0.853 | 167.8 |

Decisions (rules fixed in advance):

- Noise variance: fitted noise_var 0.0176 REJECTED (more collisions than REF), keep 0.3
- Memory time: tau = 1 s  (tau1 (1, 0, -0.9109706606574202), tau3 (11, 0, -0.859108510897164); key = collisions, timeouts, -SPL)
- Sub-goal margin: sub_margin = 0.05  (0.05: (1, 0, -0.9109706606574202), 0: (3, 2, -0.8900398861586082))

Frozen parameters: `{"labels": "clean", "clean_margin": 0.1, "noise_var": 0.3, "tau": 1.0, "sub_margin": 0.05}`
