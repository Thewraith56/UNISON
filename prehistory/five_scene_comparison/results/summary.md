# Results: proposed vs paper architecture (5 scenes x 6 robots)

## Aggregate
| Method | Scenes | Robots reached goal | Scenes with a collision | Worst min clearance (m) | Mean arrival time (s) | Map ms / robot-step |
|---|---|---|---|---|---|---|
| A_PROPOSED | 5 | 30/30 (100%) | 0 | +0.035 | 14.8 | 35.7 |
| B_PAPER_LITERAL | 5 | 17/30 (57%) | 3 | -0.050 | 18.7 | 2.0 |
| C_PAPER_plus_our_labels | 5 | 27/30 (90%) | 5 | -0.045 | 15.5 | 4.6 |
| D_PAPER_map_plus_our_planner | 5 | 26/30 (87%) | 3 | -0.007 | 14.2 | 6.4 |

## Per scene (robots reached, min obstacle clearance; ⚠ = collision)
| Scene | A_PROPOSED | B_PAPER_LITERAL | C_PAPER_plus_our_labels | D_PAPER_map_plus_our_planner |
|---|---|---|---|---|
| scene0_original | 6/6, +0.066 m | 3/6, -0.008 m ⚠ | 5/6, -0.006 m ⚠ | 2/6, +0.042 m |
| scene1_random_seed1 | 6/6, +0.049 m | 1/6, +0.050 m | 5/6, -0.045 m ⚠ | 6/6, -0.007 m ⚠ |
| scene2_random_seed2 | 6/6, +0.084 m | 4/6, -0.018 m ⚠ | 6/6, -0.016 m ⚠ | 6/6, +0.022 m |
| scene3_random_seed3 | 6/6, +0.035 m | 3/6, +0.032 m | 5/6, -0.033 m ⚠ | 6/6, -0.006 m ⚠ |
| scene4_random_seed4 | 6/6, +0.071 m | 6/6, -0.050 m ⚠ | 6/6, -0.037 m ⚠ | 6/6, -0.001 m ⚠ |
