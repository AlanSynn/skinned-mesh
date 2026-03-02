# AnyTop Real vs Bridge Comparison

| metric | anytop_real | anytop_bridge |
|---|---:|---:|
| transition_count | 19 | 19 |
| optimized_joint_count | 17 | 17 |
| excluded_joint_count | 0 | 0 |
| rejected_transition_count | 8 | 8 |
| selected_count | 17 | 17 |
| selected_intersection | 17 | 17 |
| nonzero_motion_evidence | 0 | 19 |

## Selection Delta

- only_real: []
- only_bridge: []

## Interpretation

- anytop_real uses chicken cond/motions, so link names do not match spider skin link names.
- therefore motion_energy is zero for all transitions in anytop_real, and required_area collapses to global Amin (10.0).
- despite this, MILP selection remained identical in this run.
