# Stage-52 scale/shrinkage null audit — exploratory verdict

**Status:** exploratory, claim-ineligible  
**Input:** `runs/stage52_independent_saturation_20260804/stage52_independent_saturation_scores.csv`  
**Machine-readable output:** `results/acl2027/stage52_scale_shrinkage_null_audit_20261122.json`

## Result

Using a deterministic crossed-item split (even sorted item indices for
discovery, odd indices for held-out evaluation), `lambda * additive` was the
held-out MAE winner for both predicates:

| Predicate | Additive MAE | `lambda * additive` MAE | Average MAE | Fitted lambda |
|---|---:|---:|---:|---:|
| reportative | 4.035 | 2.631 | 5.152 | 0.363 |
| factive | 2.769 | 1.217 | 3.303 | 0.208 |

The split is only a reviewer-attack diagnostic: it is small, not externally
timestamped, and was not part of the original frozen analysis. It cannot
validate or invalidate a confirmatory claim. It does establish that MAE
superiority of a saturation-like predictor is not by itself diagnostic of a
structural composition rule. Signed error, calibration, monotone-link nulls,
and crossover tests remain required.

## Research consequence

The current plan now treats this as a negative identification result. The
subadditivity residual remains scale-relative until the preregistered
monotone-link and shrinkage gates are passed on a fresh, world-disjoint
confirmation set. Mechanistic and training-stage extensions are conditional on
that gate and are not authorized by this audit.
