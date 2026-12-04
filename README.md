# 2048: a transformer afterstate TD(0) agent and its causal interpretability

| | |
|---|---|
| Agent | afterstate TD(0) on a 0.8M-parameter transformer, from scratch; no reinforcement learning library |
| Budget | 50 million environment steps per run, three seeds |
| Evaluation | frozen protocol: 1,000 games on spawn seeds 0 to 999, deterministic play, 95 percent bootstrap CIs |
| Baselines | random, greedy merge, expectimax depth 2 and 3 on a fixed heuristic |
| Interpretability | pre-registered; every mechanism claim backed by an intervention moving the network's behavior in a pre-declared direction |
| Stage 2 | learned evaluator inside expectimax, n-tuple baseline, circuit analysis, matched-budget symmetry arm ([`STAGE2.md`](STAGE2.md)) |
| PPO arm | same trunk, budget, seeds and evaluator; one configuration; stalled (section below) |
| Protocol | [`docs/PROTOCOL.md`](docs/PROTOCOL.md) |
| In this repository, with tests | environment, both learning algorithms, search baselines, evaluator, interpretability code |

## Headline results

| agent | mean score | 95% CI | P(reach 2048) |
|---|---:|---|---:|
| random | 1,103 | [1,070, 1,136] | 0.000 |
| greedy merge | 3,075 | [2,982, 3,171] | 0.000 |
| expectimax depth 2 | 29,855 | [28,968, 30,735] | 0.659 |
| expectimax depth 3 | 38,357 | [37,278, 39,410] | 0.826 |
| afterstate TD, pooled over 3 seeds | 30,026 | [29,514, 30,533] | 0.611 |

| | |
|---|---|
| TD per-seed means | 25,286, 39,551, 25,243 |
| TD policy | one move lookahead, no search over spawns |
| TD pooled minus expectimax depth 2 | +171, 95 percent interval [-856, +1,223] |
| TD best seed minus expectimax depth 3 | +1,193, [-322, +2,725] |
| Leaf evaluations per move (stage 2) | TD: 3; expectimax depth 3: 82,130 |

Full tables, seed-aware uncertainty, limitations: [`RESULTS.md`](RESULTS.md).

## Interpretability findings

Selected run: td seed 1 (frozen rule: highest mean evaluation score). Patching, steering and ablation experiments with bootstrap CIs; [`RESULTS.md`](RESULTS.md) section 5.

| finding | measurement | value | CI |
|---|---|---|---|
| Decisions change under the eight board symmetries | decision agreement under transform, final checkpoint | 63.1 percent (about 80 percent near 25M steps); afterstate value rank correlation 0.98 to 1.00 | n/a |
| Merge availability steers the afterstate value, both axes, every layer | steering effect, value units | vertical +15.7 to +51.1; horizontal +6.8 to +43.0 | excluding zero |
| Empty-cell count: most decodable feature; steering opposite to the declared direction | probe R²; steering effect | R² 0.997 to 0.998; effect -2.1 to -49.5 at every layer | excluding zero |
| Merge gap recovered by patching cell 0 after block 0 | fraction of the clean gap | horizontal 77 percent; vertical 38 percent | [0.49, 0.91]; [0.07, 0.79] |
| Head ablations | score cost: any single layer-0 head; all four layer-3 heads at once | 74 to 87 percent of score; -666 | layer 0: excluding zero; layer 3: [-3,923, +2,601] |

## Stage 2

| | |
|---|---|
| Learned value vs handcrafted heuristic, both inside expectimax depth 1, seeds 3000 to 3999 | 38,406 vs 8,042; difference +30,364 [+29,291, +31,450] |
| Handcrafted heuristic, expectimax depth 3, same seeds | 37,063 [36,030, 38,107] |
| n-tuple 8x6, afterstate TD(0), 50M steps, three seeds | 46,589 [45,791, 47,372]; minus transformer TD +17,006 [+16,058, +17,929] |
| Network truncated after block 2 (value lens) | 29,003 [26,907, 31,085] vs full 39,275 |
| D4-augmented TD updates minus control, 8M steps, two seeds | -5,543 [-6,327, -4,784] |

## PPO arm

| | |
|---|---|
| Configuration | one; policy and value heads on a shared trunk; selected from three pilot configs compared at 1.5M and 2M env steps |
| Evaluation, pooled over 3 seeds | 4,286 [4,199, 4,373]; per seed 3,906, 4,544, 4,410 |
| Sampled actions instead of argmax | 4,349 [4,265, 4,437] |
| Games reaching 2048 | none of 6,000 (argmax and sampled) |
| Policy entropy, seeds 0 to 2 | 1.10 to 1.22 nats at 0.5M steps; 0.38 to 0.40 at 2M; 0.32 to 0.44 at 50M |
| approx_kl, clip_frac at 2M, 10M, 50M | 0.0019 to 0.0039; 0.016 to 0.040 |
| Training score | 3,340 to 3,670 at 2M; 4,332 to 4,552 at 50M |

Diagnostics table: [`RESULTS.md`](RESULTS.md) section 6.

![Mean score with 95 percent CIs for every agent and baseline](results/figures/agent_comparison.png)

![Training curves for all six runs, with post-restart window refills dropped](results/figures/learning_curves.png)

## Repository layout

    rl2048/env.py            vectorized 2048, lookup-table move dynamics
    rl2048/reference.py      slow loop-based 2048, test reference for env.py
    rl2048/model.py          transformer trunk and the heads
    rl2048/ppo.py            PPO
    rl2048/td.py             afterstate TD(0)
    rl2048/heuristic.py      frozen expectimax heuristic and search
    rl2048/baselines.py      random, greedy, expectimax depth 2 and 3
    rl2048/evaluate.py       frozen evaluator
    rl2048/symmetry.py       D4 board-symmetry group, env-verified action permutations
    rl2048/interp/           causal interpretability code (H1 to H4, stage-2 circuits)
    rl2048/report.py         results aggregation, tables, figures
    rl2048/paths.py          machine-independent path form used in result files
    rl2048/search.py         expectimax over a pluggable leaf evaluator (stage 2)
    rl2048/ntuple.py         n-tuple afterstate value function (stage 2)
    rl2048/stage2/           matched-budget stage-2 arms, tail statistics
    rl2048/stage2_symmetry.py  D4-augmented TD updates (stage 2)
    docs/PROTOCOL.md         frozen protocol, pilots, outcomes, deviations
    docs/PPO_PILOTS.md       PPO pilot configurations and selection rule
    METHODOLOGY.md           study design and protocols
    RESULTS.md               results with CIs, interpretability findings, PPO arm
    STAGE2.md                stage 2: search evaluators, n-tuple baseline, circuits, matched-budget arms
    results/                 pipeline outputs: eval JSONs, training logs, figures, interp records
    scripts/                 numbered entry points; 01 to 12 stage 1, 13 to 21 stage 2, 22 to 25 PPO diagnostics and pilot runner

## Reproducing it

| install | resolves to |
|---|---|
| `uv sync --all-extras` | `uv.lock` pins: Python 3.13.7, numpy 2.3.4, torch 2.11.0, numba 0.64.0, matplotlib 3.10.7 (verified environment) |
| `pip install -e ".[train,dev]"` | lower bounds in `pyproject.toml` |

Stage 1:

    python -m pytest -q                       # 345 tests
    python scripts/01_benchmark_env.py        # environment throughput
    python scripts/02_run_baselines.py        # 4 baselines, 1000 games each; 89 min, 88 of them depth-3 expectimax
    scripts/07_train_main.sh 50000000         # six main runs, three seeds per algorithm; 31 h per run
    python scripts/05_eval_agents.py          # every run's final checkpoint, eval seeds 0..999
    python scripts/10_eval_ppo_sampled.py     # supplementary sampled-action PPO eval
    python scripts/06_make_report.py          # comparison table and figures; seconds
    python scripts/08_run_interp.py           # H1 to H4 on the selected run; 82 min
    python scripts/11_derive_interp_aggregates.py  # derived aggregates, plus the one figure that needs no checkpoint; seconds
    python scripts/12_baseline_contrasts.py   # intervals on agent-minus-baseline differences; seconds
    python scripts/22_ppo_training_diagnostics.py  # PPO diagnostics table from the training logs; seconds

| | |
|---|---|
| Training outputs | checkpoints, JSONL logs |
| [`RESULTS.md`](RESULTS.md) numbers | produced by these scripts from those artifacts |

Stage 2 ([`STAGE2.md`](STAGE2.md)):

| | |
|---|---|
| Scripts | 13 to 21 |
| Writes | only under `results/stage2/` and `results/figures/stage2/` |
| Evaluation | spawn seeds 3000 to 3999 |

    python scripts/13_stage2_control_train.py --seed 10   # matched-budget control, 8M steps
    python scripts/14_stage2_symmetry.py train --seed 10  # D4-augmented updates, same budget
    python scripts/15_stage2_tail_eval.py --arm control --runs-dir ...   # shared arm eval
    python scripts/16_stage2_control_curve.py  # control against the stage-1 logs; seconds
    python scripts/17_train_ntuple.py --seed 0 --patterns 8x6   # n-tuple baseline, 50M steps
    python scripts/18_eval_ntuple.py           # n-tuple and stage-1 runs on seeds 3000..3999
    python scripts/19_report_ntuple.py         # n-tuple tables and figures; seconds
    python scripts/20_stage2_search_evaluators.py   # learned evaluator inside expectimax
    python scripts/21_stage2_circuits.py       # attention, path patching, value lens

### Checkpoints

| | |
|---|---|
| Stage-1 scripts reading trained checkpoints | `05_eval_agents.py`, `10_eval_ppo_sampled.py`, `08_run_interp.py` |
| Size | about a gigabyte for the six runs |
| Distributed | no; from a clean clone the three scripts exit with a message naming the directory searched |
| Run without weights | test suite, four baselines, `06_make_report.py`, `11_derive_interp_aggregates.py`, `12_baseline_contrasts.py`, `22_ppo_training_diagnostics.py` |
| Regenerated byte for byte from committed artifacts | `results/comparison.json`, `results/derived_aggregates.json`, `results/baseline_contrasts.json`, `results/ppo_training_diagnostics.json`, the three main figures |

### Short run

Training budget is an argument. One TD run at a fiftieth of the budget:

    python scripts/04_train_td.py --steps 1000000 --seed 0 \
        --ckpt-dir /tmp/rl2048-smoke --log /tmp/rl2048-smoke/td_seed0.jsonl

| | |
|---|---|
| Wall time | 6.5 minutes, otherwise idle machine of the kind in [`METHODOLOGY.md`](METHODOLOGY.md) section 10 |
| Final rolling mean score | 5,105 over recent completed games (random play: 1,103) |
| Last log line | 1,000,448 env steps |
| Comparable to main runs at same step count | no |
| Epsilon schedule | anneals over first half of the given budget: exploration finished by 500,000 steps in a 1M-step run; main runs at epsilon 0.096 at 500,000 steps |
| Main TD seeds at 1M steps | 2,625, 4,273, 2,731 |

## Environment

| | |
|---|---|
| Board | standard 4x4 2048; sixteen tile exponents (2 tile = 1, empty cell = 0) |
| Moves | slide and merge each row toward one side; precomputed for all 65,536 possible rows; four table lookups per move |
| Spawns | 90 percent 2, 10 percent 4, uniform over empty cells |
| Score | standard game score: sum of values of tiles created by merges |
| Reference | `reference.py`: same game, plain loops, no tables |
| Lockstep test | 200,000 board-steps of random play through both; afterstates, rewards, legality masks, terminal flags match at every step |
| Other tests | spawn distribution; per-seed reproducibility of a game |

## Agents

| | |
|---|---|
| Trunk | sixteen cell tokens embedded by tile exponent; learned position embeddings; four pre-LN transformer layers; d_model 128; four heads; mean-pooled readout; about 0.8M parameters |
| Afterstate TD(0) | value of the board after a move, before the random spawn; one-ply lookahead from known deterministic move dynamics, no learned model; policy greedy on immediate reward plus afterstate value |
| TD source | Szubert and Jaskowski (2014), n-tuple networks replaced by a neural value function |
| PPO | on-policy actor-critic over states; clipped surrogate objective; GAE; entropy bonus; illegal actions masked at the logits; vectorized rollouts; policy and value heads on the same trunk |
| D4 symmetry augmentation | none in training (H1) |

## Protocol

| | |
|---|---|
| Protocol | [`docs/PROTOCOL.md`](docs/PROTOCOL.md), frozen 2026-07-17, before the main runs |
| Fixed by it | budget, hyperparameters, evaluation seeds and metrics, four interpretability hypotheses, negative-result criteria |
| Pilots | TD: one, defaults, no change; PPO: default and two variants, one seed each, compared at 1.5M and 2M env steps |
| H2 and H3 correction before freezing | merge availability defined per axis, not per direction; 200,000 random boards, zero up/down disagreements |

## References

Szubert, M. and Jaskowski, W. (2014). Temporal difference learning of N-tuple networks for
the game 2048. 2014 IEEE Conference on Computational Intelligence and Games (CIG),
Dortmund, Germany, pages 1 to 8. doi:10.1109/CIG.2014.6932907.

## License

| | |
|---|---|
| This repository | MIT, [`LICENSE`](LICENSE) |
| Dependencies | numpy (BSD-3), numba (BSD-2), torch (BSD-3), matplotlib (PSF-derived) |
| Data | no third-party dataset; every board and game in `results/` generated by the environment in this repository |
