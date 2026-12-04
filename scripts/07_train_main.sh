#!/bin/bash
# Launch the six main training runs: PPO and afterstate TD, three seeds each, at the
# matched env-step budget frozen in docs/PROTOCOL.md.
#
# Each run lives in its own tmux session wrapped in an until-loop. The training scripts
# exit zero only when they reach the budget, so any other exit (a crash, an out-of-memory
# kill, a session teardown) re-enters the loop and restarts with --resume, which reloads
# latest.pt and continues from the last checkpointed env step. Resume is a warm restart,
# not an exact continuation: the checkpoint carries model, optimizer, step counter, and
# wall clock, while envs, RNG streams, and rolling statistics are recreated fresh
# (disclosed in docs/PROTOCOL.md, deviations). This matters on a shared
# machine: pilot runs were killed silently more than once, and without the loop a run
# would sit dead until someone noticed.
#
# Thread limits are deliberate. PyTorch defaults to four intra-op threads per process, so
# six concurrent runs would ask for twenty-four threads on ten cores and thrash. The
# workload is bound by the numpy environment step rather than by matrix multiplies, so a
# small thread count per run costs little and leaves cores for the other runs.
#
# Requires bash and tmux; each run is a tmux session, so without tmux this script exits
# without launching anything. To train a single run without tmux, call the training
# scripts directly:
#   python scripts/04_train_td.py --steps <n> --seed 0 --ckpt-dir <dir> --log <path>
#
# Usage:
#   scripts/07_train_main.sh <total_env_steps> [runs_dir]
#
# The budget is an argument, so the same launcher serves the 50,000,000-step main runs
# (about 31 hours per run on the machine in METHODOLOGY.md section 10) and a short sanity
# run. A single TD run at 1,000,000 steps takes 6.5 minutes on an idle machine; what it
# does and does not show is in the short-run section of README.md.
#
# Inspect progress with:
#   tmux ls
#   tail -f results/train_logs/td_seed0.jsonl

set -u

STEPS="${1:?usage: 07_train_main.sh <total_env_steps> [runs_dir]}"
RUNS_DIR="${2:-$HOME/ml-data/rl-2048/runs}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$REPO/results/train_logs"

mkdir -p "$RUNS_DIR" "$LOGS"

launch() {
  local algo="$1" script="$2" seed="$3"
  local session="${algo}_s${seed}"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "session $session already running, leaving it alone"
    return
  fi
  tmux new-session -d -s "$session" \
    "set -o pipefail; cd '$REPO' && until OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python '$script' \
        --steps $STEPS --seed $seed --resume \
        --ckpt-dir '$RUNS_DIR' --log '$LOGS/${algo}_seed${seed}.jsonl' \
        2>&1 | tee -a '$RUNS_DIR/${algo}_seed${seed}.out'; do \
      echo \"run $session exited nonzero, resuming in 10s\" | tee -a '$RUNS_DIR/${algo}_seed${seed}.out'; \
      sleep 10; \
    done; echo \"run $session reached $STEPS steps\" | tee -a '$RUNS_DIR/${algo}_seed${seed}.out'"
  echo "launched $session"
}

for seed in 0 1 2; do
  launch td  scripts/04_train_td.py  "$seed"
  launch ppo scripts/03_train_ppo.py "$seed"
done

echo
echo "budget: $STEPS env steps per run, six runs, checkpoints under $RUNS_DIR"
tmux ls
