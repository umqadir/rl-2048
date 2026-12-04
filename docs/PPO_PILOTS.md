# PPO pilots

## 1. Measurements on the committed PPO runs

Training logs, three seeds (`scripts/22_ppo_training_diagnostics.py`, `results/ppo_training_diagnostics.json`):

| quantity | 0.5M | 2M | 10M | 50M |
|---|---|---|---|---|
| policy entropy (nats; four legal moves: 1.39) | 1.10 to 1.22 | 0.38 to 0.40 | 0.33 to 0.42 | 0.32 to 0.44 |
| approx_kl | 0.0027 to 0.0032 | 0.0019 to 0.0034 | 0.0029 to 0.0034 | 0.0028 to 0.0039 |
| clip_frac | 0.007 to 0.016 | 0.016 to 0.039 | 0.023 to 0.034 | 0.031 to 0.040 |
| value_loss (returns in units of 128 points) | 1.03 to 1.04 | 3.38 to 3.53 | 3.36 to 4.43 | 4.16 to 5.01 |
| grad_norm, mean pre-clip | 0.58 to 1.07 | 3.00 to 4.02 | 2.58 to 3.56 | 1.91 to 2.31 |
| mean episode length (moves) | 122 to 123 | 271 to 291 | 281 to 299 | 329 to 340 |
| training score | 1,131 to 1,155 | 3,340 to 3,670 | 3,488 to 3,812 | 4,332 to 4,552 |

| | |
|---|---|
| First update grad_norm | 18.38 to 22.38 |
| Updates after 1M steps with grad_norm above max_grad_norm 5.0 | 1.1 to 2.4 percent |

Loss-term gradients on the shared trunk, per checkpoint, three seeds (`scripts/23_ppo_gradient_diagnostics.py`, `results/ppo_gradient_diagnostics.json`; 16,384 states from the checkpoint's own sampled play):

| checkpoint (env steps) | value-term / policy-term gradient norm | cosine, policy vs value gradient | entropy-term / policy-term gradient norm | value explained variance | return mean, std (units of 128 points) |
|---:|---|---|---|---|---|
| 425,984 | 82.4 to 117.6 | -0.47 to -0.12 | 0.04 to 0.28 | 0.67 to 0.73 | 4.8 to 5.0; 1.8 to 2.0 |
| 1,605,632 | 23.0 to 153.0 | -0.23 to +0.05 | 0.05 to 0.21 | 0.79 to 0.80 | 9.9 to 12.7; 3.7 to 4.3 |
| 5,013,504 | 45.7 to 51.5 | -0.47 to -0.04 | 0.08 to 0.11 | 0.79 to 0.83 | 13.1 to 13.8; 4.3 to 4.8 |
| 50,003,968 | 6.0 to 48.6 | +0.02 to +0.26 | 0.02 to 0.16 | 0.80 to 0.83 | 14.2 to 15.8; 4.6 to 5.2 |

## 2. Frozen settings and pilot changes

| setting | frozen value | measured | pilots |
|---|---|---|---|
| Policy and value trunk | shared | value-term gradient on the trunk 6.0 to 153.0 times the policy-term gradient | separate value trunk (B, C, D) |
| Value targets | unnormalized returns, plain MSE | return mean 4.8 to 5.0 at 0.4M, 14.2 to 15.8 at 50M; value_loss 1.03 to 5.01 | running return normalization (A, C, D) |
| Value loss clipping | none | | none |
| entropy_coef | 0.01, fixed | entropy-term trunk gradient 0.02 to 0.28 times the policy term | 0.01 |
| lr | 1e-3, constant | approx_kl 0.0019 to 0.0039 from 2M to 50M | 1e-3 |
| max_grad_norm | 5.0, global | binding on 1.1 to 2.4 percent of updates after 1M | 5.0; per network when the trunks are separate |
| gamma | 0.997 (horizon about 333 moves) | episodes 271 to 340 moves from 2M on; td seed 1 evaluation games 1,937 moves | 0.997 (A, B, C); 0.999 (D) |
| gae_lambda | 0.95 | | 0.95 |
| reward_scale | 128 | | 128 |

## 3. Code options

| PPOConfig field | default | other value |
|---|---|---|
| `shared_trunk` | True (committed runs) | False: `rl2048.model.SplitPolicyValueNet`, separate value trunk, 1,595,525 parameters; policy and value gradients clipped separately at max_grad_norm; log adds grad_norm_policy, grad_norm_value |
| `value_norm` | False (committed runs) | True: `rl2048.model.RunningMeanStd` over returns; value head trained on normalized returns; output denormalized for GAE; statistics saved in the checkpoint; logged value_loss in normalized units |
| `scripts/03_train_ppo.py` flags | | `--separate-value-trunk`, `--value-norm` |
| Tests | | `tests/test_ppo_options.py` |

## 4. Pilots

| | |
|---|---|
| Seed | 0 |
| Budget | 5,000,000 env steps (run stops at 5,013,504) |
| Everything else | frozen PPO config ([`PROTOCOL.md`](PROTOCOL.md) section 3) |
| Logs | `results/pilots/pilot_{a,b,c,d}_seed0.jsonl`, `.out` |
| Checkpoints | `~/ml-data/rl-2048/pilots/pilot_{a,b,c,d}/` |

| pilot | changes from the frozen config | parameters | env steps per second | expected wall time |
|---|---|---:|---:|---:|
| A | `--value-norm` | 798,085 | 2,827 | 30 min |
| B | `--separate-value-trunk` | 1,595,525 | 1,185 | 71 min |
| C | `--separate-value-trunk --value-norm` | 1,595,525 | 997 | 84 min |
| D | `--separate-value-trunk --value-norm --gamma 0.999` | 1,595,525 | 984 | 85 min |
| total | | | | 4.5 h |

| throughput measurement | |
|---|---|
| Run | `scripts/24_run_ppo_pilots.sh 131072` (four updates per pilot), 2026-12-04 |
| Rate | last of the four updates (32,768 env steps over its wall time); pilot B fell from 1,371 to 1,185 over updates 2 to 4 |
| Machine | Apple M4, PyTorch MPS, battery power, no other training job |
| Smoke result | all four configurations ran, logged, checkpointed and exited 0; logs in `~/ml-data/rl-2048/pilot_smoke_2026-12-04/` |

## 5. Selection rule (fixed 2026-12-04, before any pilot)

| | |
|---|---|
| Window | logged records with env steps in (4,500,000, 5,032,768] |
| Score | mean rolling training score over the window |
| Entropy | mean policy entropy over the window |
| Eligible | reached 5,000,000 env steps; entropy at least 0.50 nats; score above 3,869 |
| 3,869 | highest window score of the committed PPO seeds (seed 0: 3,626; seed 1: 3,620; seed 2: 3,869) |
| Committed seeds' window entropy | 0.401, 0.273, 0.350 |
| Selected | eligible pilot with the highest window score |
| No eligible pilot | no configuration selected |
| Script | `python scripts/25_select_ppo_pilot.py`, writes `results/pilots/selection.json` |

## 6. Running

| | |
|---|---|
| Launch, from the repository root | `mkdir -p results/pilots && nohup bash scripts/24_run_ppo_pilots.sh > results/pilots/runner.log 2>&1 &` |
| Order | A, B, C, D, sequential |
| Lock | `mkdir /tmp/train.lock` before each pilot; polls every 60 s while held elsewhere; removed when the pilot ends |
| Sleep | each pilot under `caffeinate -i` |
| Restart | relaunch the same command; finished pilots skipped, an interrupted pilot resumes from `latest.pt` |
| Stop | `kill` the runner's pid; the running pilot is stopped and the lock released |
| Progress | `results/pilots/runner.log`, `results/pilots/pilot_?_seed0.out` |
