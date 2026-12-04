#!/bin/bash
# Run the PPO pilots in docs/PPO_PILOTS.md one after another, each under the machine-wide
# training lock and caffeinate -i. No tmux, no windows.
#
# Usage (detached, from the repository root):
#   nohup bash scripts/24_run_ppo_pilots.sh > results/pilots/runner.log 2>&1 &
#
# Arguments: [steps, default 5000000] [log dir, default results/pilots]
#            [checkpoint dir, default ~/ml-data/rl-2048/pilots]
#
# Lock: mkdir /tmp/train.lock before each pilot (poll every 60 s while another job holds
# it), owner.json with this pid inside, removed when the pilot ends or the script exits.
# A pilot whose checkpoint directory already holds a step-named checkpoint at or beyond
# the budget is skipped; an interrupted pilot resumes from latest.pt on the next launch.
# Stop: kill the runner's pid (it stops the running pilot and releases the lock).
# Selection afterwards: python scripts/25_select_ppo_pilot.py

set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
STEPS="${1:-5000000}"
LOGS="${2:-$REPO/results/pilots}"
CKPTS="${3:-$HOME/ml-data/rl-2048/pilots}"
LOCK=/tmp/train.lock
SEED=0

# name|extra arguments to scripts/03_train_ppo.py (everything else: frozen main-run config)
PILOTS=(
  "pilot_a|--value-norm"
  "pilot_b|--separate-value-trunk"
  "pilot_c|--separate-value-trunk --value-norm"
  "pilot_d|--separate-value-trunk --value-norm --gamma 0.999"
)

mkdir -p "$LOGS" "$CKPTS"
say() { echo "$(date '+%F %T') $*"; }

release_lock() {
  if grep -q "\"pid\": $$" "$LOCK/owner.json" 2>/dev/null; then
    rm -rf "$LOCK"
    say "lock released"
  fi
}
child=""
stop() {
  if [ -n "$child" ]; then
    pkill -TERM -P "$child" 2>/dev/null
    kill -TERM "$child" 2>/dev/null
    wait "$child" 2>/dev/null
  fi
  release_lock
}
trap 'stop; exit 130' INT TERM HUP
trap release_lock EXIT

acquire_lock() {
  until mkdir "$LOCK" 2>/dev/null; do
    sleep 60
  done
  printf '{"project": "rl-2048 ppo pilots", "pid": %d, "acquired_at": %d}\n' "$$" "$(date +%s)" \
    > "$LOCK/owner.json"
  say "lock acquired"
}

pilot_done() {  # $1 = pilot name
  local last
  last=$(ls "$CKPTS/$1/ppo_seed$SEED" 2>/dev/null | grep -E '^ckpt_[0-9]+\.pt$' | sort | tail -1 | tr -dc '0-9')
  [ -n "$last" ] && [ "$((10#$last))" -ge "$STEPS" ]
}

for entry in "${PILOTS[@]}"; do
  name="${entry%%|*}"
  extra="${entry#*|}"
  if pilot_done "$name"; then
    say "$name already at $STEPS steps, skipping"
    continue
  fi
  acquire_lock
  say "$name start: $extra"
  # shellcheck disable=SC2086
  (cd "$REPO" && exec caffeinate -i python scripts/03_train_ppo.py --steps "$STEPS" \
      --seed "$SEED" --resume --ckpt-dir "$CKPTS/$name" \
      --log "$LOGS/${name}_seed$SEED.jsonl" $extra >> "$LOGS/${name}_seed$SEED.out" 2>&1) &
  child=$!
  wait "$child"
  status=$?
  child=""
  release_lock
  say "$name exit $status"
  [ "$status" -eq 0 ] || exit "$status"
done

say "all pilots at $STEPS steps"
