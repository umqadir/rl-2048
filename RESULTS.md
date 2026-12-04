# Results

| source | content |
|---|---|
| `results/baselines.json` | scripted baselines |
| `results/agents_eval.json` | registered evaluation of all six runs |
| `results/ppo_sampled_eval.json` | supplementary sampled-action PPO evaluation |
| `results/comparison.json` | aggregation behind the evaluation tables (`scripts/06_make_report.py`) |
| `results/interp/` | per-hypothesis interpretability records |
| `results/derived_aggregates.json` | training-curve milestones and interp aggregates (`scripts/11_derive_interp_aggregates.py`) |
| `results/baseline_contrasts.json` | agent-minus-baseline differences (`scripts/12_baseline_contrasts.py`) |
| `results/ppo_training_diagnostics.json` | PPO optimization diagnostics, section 6 (`scripts/22_ppo_training_diagnostics.py`) |
| [`METHODOLOGY.md`](METHODOLOGY.md) | protocol and definitions |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | frozen protocol, pilots, outcomes, dated deviations |

## 1. TD agent and scripted baselines

| | |
|---|---|
| Budget | 50 million environment steps per run, three seeds |
| Evaluation | frozen protocol: 1,000 games, spawn seeds 0 to 999, deterministic action selection, illegal moves masked |
| Score | raw game score |
| CIs | 95 percent percentile bootstrap over games, 10,000 resamples |
| Pooled rows | three seeds' 3,000 games concatenated |

| agent | games | mean score | 95% CI | median | IQR | P(≥1024) | P(≥2048) |
|---|---:|---:|---|---:|---|---:|---:|
| random | 1000 | 1,103 | [1,070, 1,136] | 1,052 | [684, 1,372] | 0.000 | 0.000 |
| greedy merge | 1000 | 3,075 | [2,982, 3,171] | 2,870 | [1,856, 3,633] | 0.002 | 0.000 |
| expectimax d2 | 1000 | 29,855 | [28,968, 30,735] | 29,784 | [16,798, 36,573] | 0.933 | 0.659 |
| expectimax d3 | 1000 | 38,357 | [37,278, 39,410] | 36,274 | [27,734, 50,670] | 0.970 | 0.826 |
| td seed 0 | 1000 | 25,286 | [24,674, 25,901] | 25,094 | [18,537, 33,395] | 0.951 | 0.491 |
| td seed 1 | 1000 | 39,551 | [38,514, 40,590] | 35,988 | [30,593, 54,608] | 0.960 | 0.873 |
| td seed 2 | 1000 | 25,243 | [24,646, 25,855] | 24,960 | [18,422, 32,180] | 0.917 | 0.469 |
| td pooled | 3000 | 30,026 | [29,514, 30,533] | 27,794 | [20,423, 35,924] | 0.943 | 0.611 |

| | |
|---|---|
| TD pooled games reaching 2048 | 61 percent |
| TD pooled games reaching 4096 | 12 percent |
| TD policy | one-ply greedy evaluation of a learned afterstate value; no search over spawns |

![Mean score with 95 percent CIs for every agent and baseline](results/figures/agent_comparison.png)

![Max-tile distribution at game end](results/figures/max_tile_histograms.png)

## 2. TD per-seed spread and seed-aware uncertainty

| interval | resampling | captures |
|---|---|---|
| game-level | games, 3,000 pooled games as one exchangeable set | game-to-game noise |
| seed-aware (supplementary, declared 2026-07-21, not pre-registered) | training seeds with replacement, then games within each drawn seed | run-to-run variation |

| agent | pooled mean | game-level 95% CI | seed-aware 95% CI |
|---|---:|---|---|
| td | 30,026 | [29,514, 30,533] | [25,024, 39,356] |

| | |
|---|---|
| Seed-aware interval width | 14,332 points |
| Seeds 0 and 2 | 25,286 and 25,243, within 43 points |
| Seed 1 | 39,551 |
| Games ending at tile 4096 | seed 1: 33 percent; seeds 0 and 2: about 2 percent |

## 3. Contrasts against the scripted baselines

| comparison | agent mean [95% CI] | baseline mean [95% CI] | difference [95% CI] |
|---|---|---|---|
| TD pooled vs expectimax d2 | 30,026 [29,514, 30,533] | 29,855 [28,968, 30,735] | +171 [-856, +1,223] |
| TD seed 1 (maximum of three seeds) vs expectimax d3 | 39,551 [38,514, 40,590] | 38,357 [37,278, 39,410] | +1,193 [-322, +2,725] |
| TD pooled vs expectimax d3 | 30,026 [29,514, 30,533] | 38,357 [37,278, 39,410] | -8,331 [-9,539, -7,178] |

| | |
|---|---|
| TD pooled vs d2 | interval includes zero |
| TD seed 1 vs d3 | interval includes zero |
| Leaf evaluations per move (stage 2, seeds 3000 to 3999) | TD one-ply: 3; expectimax d3: 82,130 |
| Games reaching 8192 | expectimax d3: two of 1,000; no learned agent |
| Difference intervals | supplementary, not pre-registered (added 2026-07-25); two-sample percentile bootstrap, evaluator's resample count and seed; `scripts/12_baseline_contrasts.py` from the committed per-game arrays into `results/baseline_contrasts.json` |

## 4. TD training dynamics

![Training curves, all six runs](results/figures/learning_curves.png)

Training-time score: rolling mean over recent completed games, exploration on.

| run | 5M | 10M | 25M | 40M | end of training |
|---|---:|---:|---:|---:|---:|
| td seed 0 | 8,852 | 12,054 | 24,578 | 27,283 | 27,852 |
| td seed 1 | 8,475 | 11,298 | 21,767 | 39,306 | see note |
| td seed 2 | 10,512 | 12,208 | 19,080 | 31,313 | 24,544 |

| | |
|---|---|
| 25M to 40M | rising on every seed |

Note on the last column:

| | |
|---|---|
| Resumes | runs killed and resumed at fair-share slice boundaries ([`docs/PROTOCOL.md`](docs/PROTOCOL.md) section 8); each resume resets the rolling score window |
| td seed 1 | resumed twice in its final three million steps; last logged rolling mean 18,712, refilling window; window games average 1,030 moves against 1,937 in its frozen evaluation |
| td seed 1 final measures | 40M value; frozen evaluation 39,551 |
| td seed 2 | final value window-depressed relative to its 40M reading |
| Table values | records as logged |

Figure correction:

| | |
|---|---|
| Restarts per run | sixteen or seventeen, shared machine's queue |
| Effect of a restart | score window and environments emptied; weights unchanged; plotting every record draws a dip at each restart |
| Correction | records logged while a restarted run's window refills dropped; gap bridged |
| Logged points removed | 6 percent (PPO) to 23 percent (TD) |
| Restart detection | backward step in the env-step counter, or mean episode length below half the previous record's |
| Span dropped | one parallel episode's worth of env steps, fixed at the restart, never extended |
| Runs with persistently shorter games | reappear on the figure |
| Rule | `report.drop_refilling_window`; this figure only |
| Uncorrected figure | `plot_learning_curves(..., mask_refills=False)` |

## 5. Interpretability of the selected run

| | |
|---|---|
| Run | td seed 1 final checkpoint (frozen rule: highest mean evaluation score of the six runs) |
| Longitudinal analysis | 19 saved checkpoints |
| Decision readout | greedy one-ply afterstate value |
| Records | `results/interp/`, one JSON per hypothesis |
| Value units | network's own; value head trained on score divided by 128 (one unit = 128 points of future score) |
| Claims | sign and CI of an effect; not magnitude of an out-of-distribution push |

### H1: symmetry equivariance

| measurement | value |
|---|---|
| decision agreement under transform (eight board orientations, treated identically by the rules), final checkpoint | 63.1 percent |
| identity control | 100 percent |
| worst element | 180-degree rotation, 53.7 percent |
| agreement over training | 46 percent at 100k steps; about 80 percent near 25M; 63 percent at end |
| afterstate value rank correlation under transforms | 0.98 to 1.00 throughout training |
| decisions flipped by frame dependence | 37 percent |
| legal moves per greedy decision | two to four |

Causal localization, averaged over the seven non-identity group elements:

| patched unit | symmetry error recovered |
|---|---|
| any single cell | at most about 10 percent |
| D4 orbits | 17 to 42 percent |
| edges | 26 to 42 percent, by layer |
| corners | 17 to 23 percent |
| center | 18 to 25 percent |
| largest single cell, single element | 44 percent |
| whole layer (pre-registered control) | 1.0 at every layer |

![H1 equivariance across training](results/figures/h1_equivariance_over_training.png)

![Per-cell symmetry-error recovery, one panel per group element](results/figures/h1_localization.png)

| per-cell figure | |
|---|---|
| Panels | seven, one per non-identity transform |
| Maximum cell | 44 percent recovery |
| Color scale | observed data range; H3 figure uses the full range |

### H2: causally validated feature probes

| | |
|---|---|
| Probe-layer pairs | 24 (six features by four layers) |
| Passed | 12 |
| Bar (causal only) | intervention along the probe direction moves the afterstate value in the pre-declared direction, bootstrap CI excluding zero |
| Held-out decoding accuracy | reported beside every probe; not part of the bar |
| Passing probes also decoding above a feature-blind predictor | 8 of 12 |
| Passing probes not decoding above it | 4: merge availability, vertical axis, layers 1, 2, 3 (accuracy 0.50, 0.45, 0.47 vs 0.56 majority-class baseline); max-tile position, layer 2 (0.17 vs 0.45) |
| For those four | intervention result only; storage of the feature not shown |
| Failures | all twelve in `results/interp/h2_probes.json` |

| feature | steering effect (value units) | layers passed | decoding |
|---|---|---|---|
| merge availability, vertical | +15.7 to +51.1 | all four | above baseline at layer 0 only (0.65 vs 0.56) |
| merge availability, horizontal | +6.8 to +43.0 | all four | above baseline at every layer (0.62 to 0.69 vs 0.46) |
| max-tile position | layer 0: -1.8; layer 1: -21.9; layer 2: +24.3; layer 3: +101.5 | 2, 3 | layer 2: 0.17 vs 0.45 |
| row monotonicity | +6.4 at layer 2 | 2 | see figure |
| column monotonicity | +6.9 at layer 3 | 3 | see figure |
| empty-cell count | -2.1 to -49.5, opposite to the declared direction, CIs excluding zero | none | R² 0.997 to 0.998 at every layer |

![H2 probe accuracy by layer](results/figures/h2_probe_accuracy_by_layer.png)

### H3: matched-pair localization

| pair suite | clean gap (value units) |
|---|---:|
| merge, vertical axis | +5.0 |
| merge, horizontal axis | +5.3 |
| max tile in corner vs off it | +0.44 |

| suite | patch | recovered | CI |
|---|---|---|---|
| horizontal merge | cell 0, output of block 0 | 77 percent | [0.49, 0.91] |
| vertical merge | cell 0, output of block 0 | 38 percent | [0.07, 0.79] |
| corner | cells the max tile was moved between, layer 0 | 58 percent | [0.38, 0.99] |
| every suite (whole-layer control) | whole layer, every layer | exactly 1.0 | n/a |

Edited cells of the merge pairs: spread across the whole board.

![H3 matched-pair localization](results/figures/h3_localization.png)

### H4: head ablations grounded in play

| | |
|---|---|
| Ablation | mean-ablation, heads one at a time and in combinations |
| Game set | pre-registered 200 games, seeds 2000 to 2199 |
| Unablated mean | 38,805 |

| head set | score cost [95% CI] |
|---|---|
| each layer-0 head, individually | 28,743 to 33,740 (74 to 87 percent of score); CI lower bounds at least 26,240 |
| layer-1 heads, three of four, individually | 20,980 [18,268, 23,783]; 13,651 [10,748, 16,639]; 8,111 [5,102, 11,207] |
| fourth layer-1 head | CI includes zero |
| each layer-2 and layer-3 head, individually | point estimates -1,811 to +1,028; CIs include zero |
| all four layer-3 heads (implicated by H1 per-cell patching) | -666 [-3,923, +2,601] |
| all four layer-1 heads | 35,204 [32,826, 37,647] |
| top-3 layer-0 combination | 35,988 [33,617, 38,429]; agent drops to 2,817 (greedy baseline 3,075) |

| | layer | joint ablation cost of its four heads |
|---|---|---|
| H1: largest patching effect on the symmetry metric | 3 | -666 [-3,923, +2,601] |
| H3: implicated layer | 1 | 35,204 [32,826, 37,647] |

| | |
|---|---|
| Heads with ablation CI excluding zero | seven: all four layer-0 heads, three layer-1 heads; attention-pattern descriptions limited to these (pre-registered rule) |
| Layer-2 and layer-3 heads | no ablation cost detectable on 200 games, individually or (layer 3) jointly |

![H4 head ablations](results/figures/h4_head_ablation.png)

### Summary

| | |
|---|---|
| Steering effects with CIs excluding zero in the declared direction | merge availability, both axes, all four layers; max-tile position, layers 2 and 3; row monotonicity, layer 2; column monotonicity, layer 3 |
| Head ablations with CIs excluding zero | all four layer-0 heads; three of four layer-1 heads |
| Symmetry | decision agreement 63.1 percent at the final checkpoint, about 80 percent near 25M steps; afterstate value rank correlation 0.98 to 1.00 |
| Best-decoding probe | empty-cell count, R² 0.997 to 0.998; steering opposite to the declared direction at all four layers |

## 6. PPO arm: one configuration, stalled

| | |
|---|---|
| Configuration | frozen PPO config, [`docs/PROTOCOL.md`](docs/PROTOCOL.md) section 3; policy and value heads on one shared trunk; unnormalized value targets |
| Pilots behind it | default and two variants, one seed each, compared at 1.5M and 2M env steps, stopped at 2.2M to 2.3M ([`docs/PROTOCOL.md`](docs/PROTOCOL.md) section 4) |
| Budget, seeds, evaluation | as for TD: 50M env steps, seeds 0 to 2, frozen evaluator (argmax over masked logits) |

| run | games | mean score | 95% CI | median | IQR | P(≥1024) | P(≥2048) |
|---|---:|---:|---|---:|---|---:|---:|
| ppo seed 0 | 1000 | 3,906 | [3,766, 4,045] | 3,428 | [2,342, 5,385] | 0.016 | 0.000 |
| ppo seed 1 | 1000 | 4,544 | [4,387, 4,703] | 3,932 | [2,688, 6,277] | 0.030 | 0.000 |
| ppo seed 2 | 1000 | 4,410 | [4,257, 4,564] | 3,610 | [2,636, 6,084] | 0.028 | 0.000 |
| ppo pooled | 3000 | 4,286 | [4,199, 4,373] | 3,614 | [2,527, 5,832] | 0.025 | 0.000 |

| run | argmax mean [95% CI] | sampled mean [95% CI] (supplementary, declared 2026-07-20) |
|---|---|---|
| ppo seed 0 | 3,906 [3,766, 4,045] | 4,141 [4,005, 4,277] |
| ppo seed 1 | 4,544 [4,387, 4,703] | 4,369 [4,219, 4,517] |
| ppo seed 2 | 4,410 [4,257, 4,564] | 4,538 [4,371, 4,701] |
| pooled | 4,286 [4,199, 4,373] | 4,349 [4,265, 4,437] |
| pooled, seed-aware 95% CI | [3,925, 4,561] | [4,144, 4,545] |

| | |
|---|---|
| Sampled minus argmax, pooled | 63 points, 1.5 percent |
| 2026-07-20 audit, seed 0, 5M-step checkpoint, 200 games | argmax 2,835 [2,658, 3,019]; sampled 3,618 [3,319, 3,925] |
| Games reaching 2048 | none of 6,000 evaluated (argmax and sampled combined) |
| PPO pooled vs greedy merge | +1,212 [+1,083, +1,341] |
| PPO pooled vs expectimax d2 | -25,568 [-26,480, -24,654] |

Training-time score (rolling mean over recent completed games, sampled actions):

| run | 5M | 10M | 25M | 40M | end of training |
|---|---:|---:|---:|---:|---:|
| ppo seed 0 | 3,539 | 3,488 | 3,735 | 4,017 | 4,332 |
| ppo seed 1 | 3,615 | 3,802 | 4,030 | 4,483 | 4,497 |
| ppo seed 2 | 4,106 | 3,812 | 4,152 | 4,360 | 4,552 |

Optimization diagnostics, logged record nearest each milestone (`scripts/22_ppo_training_diagnostics.py`, `results/ppo_training_diagnostics.json`; entropy maximum with four legal moves 1.39 nats):

| run | env steps | entropy (nats) | approx_kl | clip_frac | training score |
|---|---:|---:|---:|---:|---:|
| ppo seed 0 | 491,520 | 1.13 | 0.0030 | 0.009 | 1,131 |
| ppo seed 0 | 1,998,848 | 0.39 | 0.0028 | 0.024 | 3,670 |
| ppo seed 0 | 9,994,240 | 0.42 | 0.0029 | 0.023 | 3,488 |
| ppo seed 0 | 50,003,968 | 0.44 | 0.0028 | 0.031 | 4,332 |
| ppo seed 1 | 491,520 | 1.10 | 0.0032 | 0.007 | 1,154 |
| ppo seed 1 | 1,998,848 | 0.38 | 0.0034 | 0.039 | 3,340 |
| ppo seed 1 | 9,994,240 | 0.35 | 0.0029 | 0.026 | 3,802 |
| ppo seed 1 | 50,003,968 | 0.41 | 0.0039 | 0.039 | 4,497 |
| ppo seed 2 | 491,520 | 1.22 | 0.0027 | 0.016 | 1,155 |
| ppo seed 2 | 1,998,848 | 0.40 | 0.0019 | 0.016 | 3,575 |
| ppo seed 2 | 9,994,240 | 0.33 | 0.0034 | 0.034 | 3,812 |
| ppo seed 2 | 50,003,968 | 0.32 | 0.0037 | 0.040 | 4,552 |

## 7. Limitations

| limitation | detail |
|---|---|
| Three TD seeds | between-seed variance not estimable; seed-aware interval (section 2) 25,024 to 39,356 for pooled mean 30,026 |
| No multiple-comparison correction in section 5 | 24 probe-layer pairs and 19 ablated head sets, each with its own uncorrected 95 percent interval; none asked for by the pre-registration; smallest ablation drop with CI excluding zero 8,111 [5,102, 11,207] vs unablated 38,805; null head sets -1,811 to +1,028 |
| One budget, one game | 50M environment steps, 2048 only |
| PPO arm | one hyperparameter configuration; pilot comparison at 1.5M and 2M env steps |
| Matched environment interaction, not compute | TD: up to four afterstate evaluations per move, about 2.7 times more optimizer steps; PPO: three optimization epochs per transition; wall clock 30.6 to 31.4 hours per run; [`METHODOLOGY.md`](METHODOLOGY.md) section 1 |
| Own environment | standard rules and spawn probabilities, exponent cap 15; no external implementation benchmarked |
