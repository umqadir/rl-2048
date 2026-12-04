# Stage 2

| | |
|---|---|
| Status | not pre-registered; no registered number revised ([`docs/PROTOCOL.md`](docs/PROTOCOL.md)) |
| Outputs | `results/stage2/` and `results/figures/stage2/` only |
| Evaluation seeds | spawn seeds 3000 to 3999 |
| Registered sets, not replayed | evaluation 0 to 999; head ablation 2000 to 2199 |
| Uncertainty | 95 percent percentile bootstrap over games, 10,000 resamples, harness's fixed resample seed; interval on the difference for every two-condition comparison |
| Trained-arm budget (section 4) | 8,000,000 environment steps vs registered 50,000,000 |
| Trained-arm schedule | epsilon annealed over half of the 8M budget; arms are not stage-1 runs stopped early |
| Trained-arm comparison | arm minus control, same budget and schedule |

## 1. The learned value function inside expectimax

| | |
|---|---|
| Stage-1 agents compared | learned afterstate value, greedy at one ply; handcrafted heuristic inside depth-3 expectimax (evaluator and search both differ) |
| Held fixed | search |
| Varied | leaf evaluator only |
| Contents | tables, difference intervals at each depth, depth-1 identity check, leaf and node counts, limitations |
| Report | [`results/stage2/search_evaluators.md`](results/stage2/search_evaluators.md) |
| Data | [`results/stage2/search_evaluators.json`](results/stage2/search_evaluators.json) |
| Script | `scripts/20_stage2_search_evaluators.py` |

## 2. The n-tuple baseline

| | |
|---|---|
| Module | `rl2048/ntuple.py` (architecture from the 2048 literature) |
| Learning rule | afterstate TD(0), same as the transformer runs |
| Environment | same |
| Budget | 50,000,000 environment steps (registered budget) |
| Reward | raw game score (transformer runs: score scaled by 128) |
| Training action selection | greedy (transformer runs: epsilon-greedy) |
| Pattern sets | 8x6, 4x6 |
| Training seeds | three per pattern set, pooled |
| Evaluation | spawn seeds 3000 to 3999 |

| agent | mean [95% CI] | seed-aware 95% CI |
|---|---|---|
| n-tuple 8x6 | 46,589 [45,791, 47,372] | [45,663, 47,508] |
| n-tuple 4x6 | 39,920 [39,191, 40,644] | [38,324, 41,826] |
| transformer TD, stage-1 runs replayed | 29,584 [29,087, 30,108] | [24,716, 38,247] |

| difference | value [95% CI] |
|---|---|
| 8x6 minus pooled transformer | +17,006 [+16,058, +17,929] |
| 8x6 minus td_seed1 (strongest registered run) | +8,183 [+6,865, +9,483] |

| wall time, 50,000,000 steps | runs |
|---|---|
| n-tuple 8x6, CPU | 106.1, 107.1, 106.7 minutes |
| registered TD runs, GPU | 30.63, 30.64, 30.66 hours |
| conditions | both sets under concurrency on a shared machine, not isolated timings |

| seed-set check | |
|---|---|
| Six registered checkpoints, seeds 3000 to 3999 vs 0 to 999 | mean shift -1,145 to +372; all six intervals cover zero |

Tables: [`results/stage2/ntuple_table.txt`](results/stage2/ntuple_table.txt). Full record with difference intervals: [`results/stage2/ntuple_report.json`](results/stage2/ntuple_report.json).

## 3. The interpretability extension

| | |
|---|---|
| Script | `scripts/21_stage2_circuits.py` |
| Checkpoint | the archived stage-1-selected checkpoint; no training |
| Starting point | seven attention heads carrying play strength by stage-1 ablation |
| Analyses | attention patterns of the seven heads tested causally (pattern replaced, value vectors board-dependent); path patching from each significant head to one downstream receiver at a time; value lens (network's own readout at each depth); sublayer ablations by depth |
| Boards | 1,024 held-out (observational and path analyses); 128 (single-cell interventions) |
| Games | 200 per behavioural condition, spawn seeds 3000 to 3199 |
| Attention reconstruction control | maximum absolute error 1.67e-6 |
| Path cover vs whole-head ablation | reproduced to 6.10e-5 |
| Deepest value-lens row | bit-identical to the unmodified network |
| Scope | single stage-1-selected run; 200-game intervals cover game noise, not training-seed variation; other two TD seeds not analysed |

Records: [`s1_attention_patterns.json`](results/stage2/s1_attention_patterns.json), [`s2_path_patching.json`](results/stage2/s2_path_patching.json), [`s3_value_lens.json`](results/stage2/s3_value_lens.json), [`s4_depth_geometry.json`](results/stage2/s4_depth_geometry.json), [`s4_symmetry_recovery.json`](results/stage2/s4_symmetry_recovery.json), [`behaviour.json`](results/stage2/behaviour.json).

### 3.1 What the significant heads read

| head | target cells | attention mass vs uniform [95% CI] |
|---|---|---|
| L0H0 | construction-defined merge partner of the query cell | 6.38 [6.14, 6.61] |
| L0H2 | merge partner | 2.63 [2.49, 2.77] |
| L0H0, L0H2 | orthogonal neighbours | about 3.25 |
| L0H3 (broader) | orthogonal neighbours | 1.80 [1.79, 1.81] |
| L1H0 | maximum-tile cell | 2.63 [2.54, 2.72] |
| L1H1 | empty cells | 1.54 [1.51, 1.58] |

Heads described: only the seven selected causally in stage 1; none selected from its attention map.

| head | pattern replacement | score drop [95% CI] |
|---|---|---|
| each first-block head | suite-mean pattern | 18,346 to 33,265 |
| each first-block head | uniform pattern | 23,175 to 33,165 |
| L1H1 | mean pattern | 11,053 [8,133, 13,913] |
| L1H2 | mean pattern | 9,406 [6,156, 12,593] |
| L1H0 | mean or uniform pattern | not detectable on this 200-game set (whole-head ablation significant in stage 1) |

### 3.2 Where the head outputs go

| head | strongest route | share of whole-head-ablation decision flips [95% CI] |
|---|---|---|
| L0H0 | same-block MLP (MLP0) | [0.78, 0.88] |
| L0H1 | MLP0 | [0.81, 0.92] |
| L0H2 | MLP0 | [0.88, 0.96] |
| L0H3 | MLP0 | [0.98, 1.10] |
| L0H0 to L0H3, range | MLP0 | 83.2 to 103.5 percent |
| L1H0 | readout, direct | 76.9 percent [0.69, 0.85] |
| L1H1 | MLP3 | 69.4 percent [0.62, 0.77] |
| L1H2 | MLP3 | 79.4 percent [0.70, 0.90] |

| played-game path test | score loss |
|---|---|
| selected L0-to-MLP0 paths | 27,945 to 32,595 |
| L0-to-readout paths (four first-block deltas delivered only to the final readout) | intervals contain zero |

### 3.3 Where the value becomes usable

| lens depth | fitted linear probe R-squared for final value | truncated network score [95% CI] | below full network |
|---|---|---|---|
| block 0 | n/a | 1,419 (near random-play strength) | n/a |
| block 1 | 0.994 | 22,740 [20,614, 24,848] | 16,535 |
| block 2 | 0.998 | 29,003 [26,907, 31,085] | 10,272 [7,062, 13,422] |
| full network | n/a | 39,275 | n/a |

| sublayer ablated | score cost [95% CI] |
|---|---|
| attention 0, MLP 0, attention 1 (each) | 35,543 to 37,542 |
| MLP 1 | 8,446 [5,502, 11,373] |
| attention 2, MLP 2, attention 3 | intervals contain zero |
| MLP 3 | 10,880 [7,328, 14,373] |

| held-out boards | |
|---|---|
| mean per-cell symmetry recovery | 0.021 to 0.042 at every layer; no monotone rise |
| cell-patch locality | 0.561 after block 0 to 1.000 after block 3 (monotone) |
| cell-patch readout gain | 0.0475 to 0.0289 |

## 4. The matched-budget arms

| | |
|---|---|
| Budget | 8,000,000 environment steps |
| Training seeds | 10, 11 (stage-1 training seeds: 0 to 2) |
| Control | `rl2048.td.train` with an unmodified `rl2048.td.TDConfig`; registered recipe, budget the only change |
| Symmetry arm | D4 augmentation on every TD update: all eight images of each afterstate in the batch, each regressed toward the same scalar target; update batch 512 to 4,096 boards |
| Acting during training | unchanged |
| Evaluation | same script, same one-ply argmax policy, spawn seeds 3000 to 3999 |
| Matched quantity | environment interaction, not compute |
| Wall time, symmetry arm | 26,976 and 25,382 seconds |
| Wall time, control | 12,694 and 12,542 seconds |
| Timing conditions | concurrent, shared machine |

| epsilon schedule | |
|---|---|
| `eps_fraction` | 0.5 (epsilon annealed over the first half of the given budget) |
| Both arms | fully greedy from 4,000,000 steps |
| Stage-1 run at 4,000,000 steps | epsilon 0.084 |
| Training score at 8,000,000 steps, control seeds | 20,279 and 21,393, epsilon 0 |
| Training score at 8,000,000 steps, three stage-1 TD runs | 10,449, 10,764, 11,543, epsilon 0.068 |
| Record | [`results/stage2/control_budget_check.json`](results/stage2/control_budget_check.json) |

| metric (pooled over seeds 10 and 11, spawn seeds 3000 to 3999) | control | symmetry arm | difference [95% CI] |
|---|---:|---:|---|
| mean score | 22,712 | 17,169 | -5,543 [-6,327, -4,784] |
| P(>=2048) | 0.475 | 0.310 | -0.165 [-0.196, -0.136] |
| P(>=4096) | 0.068 | 0.013 | -0.055 [-0.068, -0.043] |
| games ending on 1024 | 0.343 | 0.425 | +0.082 [+0.051, +0.111] |
| games ending on 2048 | 0.407 | 0.297 | -0.110 [-0.140, -0.081] |

| training seed | control mean | symmetry arm mean |
|---|---:|---:|
| 10 | 17,958 | 13,987 |
| 11 | 27,466 | 20,351 |

| | |
|---|---|
| Direction | both training seeds lower under augmentation |
| Max-tile change | shift down one bin, not only a thinner tail |
| Scope | 8M env steps, two training seeds; intervals over games |

Per-seed and pooled results, interval on every arm-minus-control difference including each max-tile bin: [`results/stage2/control_eval.json`](results/stage2/control_eval.json), [`results/stage2/symmetry_eval.json`](results/stage2/symmetry_eval.json).
