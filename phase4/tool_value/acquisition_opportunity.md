# First budgeted development screen

Within each riskfit fold, only the other riskfit folds fit risk heads. The frozen original encoding and classifier heads predate the screen. The policy comparison uses the disjoint policy-validation split with 67 initial negatives and 11 initial false negatives. K is 13 and B is 33. Historical test labels were omitted from development and tool preparation.

| Strategy | Captured / 11 | DINO | MONET | Stability |
|---|---:|---:|---:|---:|
| Base ranking | 3 | 0 | 0 | 0 |
| C2 direct DINO | 2 | 33 | 0 | 0 |
| Equal-weight fusion | 2 | 33 | 0 | 0 |
| R1 Boundary, High Risk, VOI (each) | 6 | 33 | 0 | 0 |
| R3 shared-mask Fixed | 4 | 17 | 16 | 0 |
| R3 shared-mask High Risk | 7 | 22 | 11 | 0 |
| R3 shared-mask VOI | 7 | 0 | 33 | 0 |
| R5 shared-mask Fixed | 3 | 9 | 0 | 8 |
| R1 Random, 20 seeds | 4.10 mean (range 2–6) | 33 | 0 | 0 |

The two R3 strategies captured five more FN than direct DINO, with empirical conditional patient-component intervals of [15.4,75.0] pp and [16.7,75.0] pp. These intervals hold the realized queues fixed and omit selection and model-fitting uncertainty. Both strategies gained only one capture (9.1 pp) over the best DINO-only risk strategy. The VOI trajectory selected MONET exclusively. This indicates possible value in the numeric image representation, with no evidence yet that tool diversity explains its result. Full-information R2/R3 found three/two additional FN relative to full-information R1 and lost none. Those measurements exceeded the main budget. Four-fold riskfit capture summed to 10/19 on R1, 9/19 on R2 and 10/19 on R3, which limits confidence in the policy-validation advantage.

- KEEP DINO as the strong comparator and alternative action.
- KEEP MONET numeric embedding similarities for the expanded screen. Concept semantics remain unknown with zero independent reviews. The numeric representation alone establishes no evidence for H5.
- DROP stability from prospective default allocation. Fixed R5 captured 3/11 and full-information R5 added no FN relative to R1.
- INSUFFICIENT quality. Full-information R4 added one FN, but riskfit fold totals and held development AUROC were lower than R1. Preserve quality as a separate audit input.
- The label-aware trivial upper bound is 11/11. No oracle action trajectory was evaluated.

A 24-case probe performed 19 physical MONET calls. For the subsequent 204-case bank, all three tools completed 204/204. Actual forward counts were 0 for DINO, 160 for MONET and 84 for stability. There were zero API calls. Cached replay still charged every action its logical cost. Core comparisons and the group breakdown are in the adjacent aggregate CSVs.
