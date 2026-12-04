# Protocol

| | |
|---|---|
| Frozen | 2026-07-17, before the main training runs |
| Later changes | dated entries in section 8 |
| Pre-freeze corrections | H1, H2, H3, dated 2026-07-17, section 6 |

## 1. Task and agents

| | |
|---|---|
| Environment | standard 4x4 2048; spawns 90 percent tile 2, 10 percent tile 4, uniform over empty cells; tile exponents capped at 15 (32768) |
| Score | cumulative merge reward (sum of values of tiles created by merges) |
| Reported numbers | raw game score and max tile only; training reward may be scaled |
| Agents | PPO and afterstate TD(0), from scratch, same transformer trunk |
| PPO | on-policy actor-critic over states; clipped surrogate; GAE; illegal actions masked at the logits; entropy bonus |
| Afterstate TD | TD(0) on afterstates; acting greedy one-ply over r + V(afterstate); annealed exploration in training |

## 2. Budget, seeds, stopping

| | |
|---|---|
| Budget B | 50,000,000 environment steps per run, both algorithms |
| Matched quantity | environment steps; not wall clock, not gradient updates |
| Seeds | 0, 1, 2 per algorithm; six runs |
| Stopping | at the budget; no extension or early stop from results, except as a logged deviation |
| Checkpoints | log schedule, for the interpretability phase |
| Pilot allowance | at most 10,000,000 environment steps per algorithm; pilots not reported as results |
| Registered hardware | one rented Linux box, one NVIDIA RTX A5000, 9 vCPUs, six runs concurrent |
| Measured on it | single run: PPO about 16,400, TD about 18,200 env steps per second; six concurrent: about 2,900 to 3,900 each, aggregate about 16,700 |
| Executed on | Apple M4, PyTorch MPS (deviation, section 8) |

## 3. Frozen configurations

| trunk | value |
|---|---|
| Tokens | 16 cells, embedded by tile exponent |
| Layers | 4 pre-LN transformer layers |
| d_model | 128 |
| Heads | 4 |
| MLP hidden | 512 |
| Readout | mean pool |
| Parameters | PPO 798,085 (policy and value heads); TD 797,569 (value head) |

| PPO | value |
|---|---|
| n_envs | 512 |
| rollout_len | 64 |
| gamma | 0.997 |
| gae_lambda | 0.95 |
| clip | 0.2 |
| epochs | 3 |
| minibatches | 8 |
| lr | 1e-3 |
| entropy_coef | 0.01 |
| value_coef | 0.5 |
| max_grad_norm | 5.0 |
| reward_scale | 128.0 |
| Value loss | plain MSE, unclipped |
| Advantages | normalized per batch |
| Illegal actions | masked at the logits |

| Afterstate TD | value |
|---|---|
| n_envs | 512 |
| lr | 1e-4 |
| gamma | 1.0 |
| reward_scale | 128.0 |
| epsilon | linear 0.10 to 0.0 over the first half of the budget |
| max_grad_norm | 0.5 |
| Updates | one optimizer step per vector env step |

## 4. Pilots

| pilot | config | stopped at (env steps) | training score (rolling mean, recent games) | other measurements | decision |
|---|---|---:|---|---|---|
| TD | defaults | 3.07M | 2,019 at 500k; 3,218 at 1M; 4,200 at 2M; 7,497 at 3M | loss stable; value estimates growing | no TD change |
| PPO default | lr 3e-4, max_grad_norm 0.5 | 2.2M | 1,283 at 1M; 2,933 at 2M; 3,309 at 2.2M | approx_kl 0.001 to 0.004; clip_frac 0.01 to 0.03; grad_norm up to 6.6 against max_grad_norm 0.5 | not frozen |
| PPO config A | max_grad_norm 5.0 | 2,293,760 | 2,821 at 1.5M; 3,088 at 2M | | not frozen |
| PPO config B | max_grad_norm 5.0, lr 1e-3 | 2,228,224 | 3,168 at 1.5M; 3,674 at 2M | | frozen as the PPO config |

| | |
|---|---|
| Seeds per pilot | one |
| PPO config frozen | config B: highest training score of the three at every step compared |

## 5. Evaluation protocol

| | |
|---|---|
| Games | 1,000 per agent and per baseline |
| Spawn seeds | 0 to 999; deterministic given seed and policy |
| Action selection | PPO: argmax of masked policy logits; TD: greedy afterstate value; illegal moves masked |
| Mean score | 95 percent bootstrap CI, 10,000 resamples, fixed resample seed |
| Median, IQR | reported |
| Max tile | histogram |
| P(max tile >= 1024), P(max tile >= 2048) | Wilson 95 percent CIs |
| Moves per game | context only |
| Baselines | uniform random over legal moves; one-step greedy merge score; expectimax depth 2; expectimax depth 3 |
| Expectimax heuristic | weights fixed in code before any learned-agent evaluation; not tuned afterward |
| Reporting | per seed and pooled over seeds |
| Registered headline | pooled mean score per algorithm at the matched budget |
| Interpretability run | the single run (algorithm, seed) with the highest mean evaluation score |

## 6. Interpretability protocol

| | |
|---|---|
| Runs analysed | the selected run's final checkpoint; saved training checkpoints for longitudinal analyses |
| Evidence bar | every claim backed by an intervention; probe accuracy and attention patterns are context only |
| Excluded | t-SNE or UMAP tours; saliency-only figures; single-neuron stories without intervention evidence |

| hypothesis | registered measurement | criterion |
|---|---|---|
| H1 symmetry equivariance | fixed suite of held-out boards; D4, eight elements, actions permuted; PPO: mean KL(policy(g s) \|\| g policy(s)); TD: decision agreement and Spearman correlation of afterstate values under g; across checkpoints; residual-stream patching between g s and s runs | localization reported per cell and per position subset |
| H2 feature probes | linear probes per layer; features: empty-cell count, max-tile position, merge availability, row monotonicity, column monotonicity | intervention along the probe direction (or matched-pair swap) moves logits or afterstate value in the predicted direction, bootstrap CI excluding zero; failures reported as negative results |
| H3 matched-pair localization | board pairs differing in one declared feature (primary: merge availability along one axis; secondary: max-tile corner position); activation patching per layer and per position, clean into corrupted | fraction of the decision-relevant difference recovered, bootstrap CI over the pair suite; suites from seeded scripts |
| H4 head ablations | mean-ablate each head and the combinations implicated by H1 to H3; mean score over seeds 2000 to 2199 | bootstrap CI on the score change; attention-pattern descriptions only for heads whose CI excludes zero |

| pre-freeze correction (2026-07-17) | registered form |
|---|---|
| H1 granularity | whole-layer patching recovers 1.0 at every layer by construction; reported as a correctness control; localization at per-cell and position-subset granularity |
| H2 merge availability | axis property, not direction property; up equals down and left equals right on 200,000 random boards (zero disagreements); the two axes differ on 82,182 of them; two axis-level probes; claims at axis level |
| H3 primary feature | merge availability along one axis; the earlier one-direction wording describes a pair that cannot be constructed |

## 7. Outcomes

| registered item | outcome | source |
|---|---|---|
| Pooled mean score, TD | 30,026 [29,514, 30,533] | `results/comparison.json` |
| Pooled mean score, PPO | 4,286 [4,199, 4,373] | `results/comparison.json` |
| Interpretability run | td seed 1, mean 39,551 | `results/agents_eval.json` |
| H1 | decision agreement under transform 63.1 percent at the final checkpoint, about 80 percent near 25M steps; afterstate value rank correlation 0.98 to 1.00; no single cell recovers more than about 10 percent of the symmetry error averaged over elements; whole-layer control 1.0 | `results/interp/h1_equivariance.json`, `results/derived_aggregates.json` |
| H2 | 12 of 24 probe-layer pairs pass; merge availability passes on both axes at all four layers; empty-cell count fails at all four layers (effect opposite to the declared direction) | `results/interp/h2_probes.json` |
| H3 | horizontal merge: cell 0 after block 0 recovers 77 percent [0.49, 0.91]; vertical merge: 38 percent [0.07, 0.79]; corner: 58 percent [0.38, 0.99]; whole-layer control 1.0 | `results/interp/h3_matched_pairs.json` |
| H4 | seven heads with ablation CI excluding zero: all four layer-0 heads, three layer-1 heads; layer-2 and layer-3 heads indistinguishable from zero | `results/interp/h4_head_ablation.json` |

## 8. Deviations

| date | item | record |
|---|---|---|
| 2026-07-17 | hardware | runs on the registered box completed; artifacts lost when the provider force-stopped the pod and discarded its container disk; six runs re-executed on Apple M4 (PyTorch MPS), same configs, seeds and budget; training logs and a 20-game smoke evaluation of the lost runs' 10M-step checkpoints were seen beforehand; no hyperparameter, code or protocol change; nothing from the lost runs reported |
| 2026-07-20 | interim audit, ppo seed 0 at 5,013,504 env steps, 200 games, seeds 0 to 199 | argmax 2,835 [2,658, 3,019]; sampled from the masked softmax 3,618 [3,319, 3,925]; mean per-state entropy 0.39 nats; sampled action equals argmax 83 percent; argmax action shares: right 69.4, down 19.1, up 11.4, left 0.1 percent; games reaching 1024: argmax 0, sampled 4 |
| 2026-07-20 | decision from the audit | argmax stays the registered evaluation for both algorithms; no code or hyperparameter change; supplementary sampled-action PPO evaluation added (`scripts/10_eval_ppo_sampled.py`) |
| 2026-07-20 | reporting | resumes from checkpoints leave backward env-step jumps in the logs; training-curve figures drop superseded records |
| 2026-07-21 | resume semantics | warm restart: checkpoint carries weights, optimizer, env-step counter, wall clock; environment boards, RNG states, partial-episode statistics and TD's pending transition recreated; at most 512 TD transitions lost per restart |
| 2026-07-21 | final counters | first counter value at or beyond B: 50,003,968 (PPO, 32,768 per update), 50,000,384 (TD, 512 per step) |
| 2026-07-21 | supplementary inference | per-seed means and a hierarchical bootstrap (training seeds, then games); pooled game-level CI stays the headline |
| 2026-07-25 | count correction to the 2026-07-20 reporting entry | backward jumps in all six logs: ppo seeds 0, 1, 2: 13, 10, 14; td seeds 0, 1, 2: 8, 8, 6; 16 or 17 restarts per run including those without a backward jump; training-curve figure drops records logged while a restarted run's score window refills |
