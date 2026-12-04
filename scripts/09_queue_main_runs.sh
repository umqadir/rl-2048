#!/bin/bash
# Fair-share queue runner for the six main training runs on a shared machine.
#
# This is optional. scripts/07_train_main.sh is the entry point that launches the runs;
# this wrapper only exists for the case where the machine is running other training jobs
# at the same time and the six runs have to take turns with them. It is what the six main
# runs of this study were executed under (METHODOLOGY.md section 10).
#
# Requires bash, tmux, and macOS caffeinate. Without caffeinate the machine may sleep
# mid-slice; drop that line to run elsewhere.
#
# The protocol is one lock directory, /tmp/ml-train.lock, created by atomic mkdir, with a
# json file inside naming the owning pid. Any job that honours it serializes against any
# other. This script:
#
#   1. Polls until it can acquire the lock (never a one-shot attempt), clearing it
#      only if the recorded owner pid has been continuously dead for STALE_SECS.
#   2. Holds the lock for at most SLICE_SECS at a time. Within a slice it launches
#      the six runs via 07_train_main.sh (tmux sessions, until-loop crash resume,
#      checkpoints under ~/ml-data/rl-2048), then stops them cleanly at the slice
#      boundary. Runs resume from latest.pt, which training refreshes atomically
#      every ten minutes, so a slice boundary costs minutes of progress at most.
#   3. Releases the lock between slices and yields for YIELD_SECS so other jobs
#      waiting on the same lock can interleave, then re-queues.
#   4. Judges completion from checkpoints on disk (a step-named checkpoint at or
#      beyond the budget), not from log lines. When all six runs are complete it
#      releases the lock, writes a DONE marker, and exits.
#
# Run detached (tmux new-session -d), so it survives the launching shell:
#   tmux new-session -d -s rl2048_queue "bash scripts/09_queue_main_runs.sh"
#
# Progress: tail -f ~/ml-data/rl-2048/queue.log

set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOCK=/tmp/ml-train.lock
STEPS=50000000
RUNS_DIR=$HOME/ml-data/rl-2048/runs
QLOG=$HOME/ml-data/rl-2048/queue.log
DONE_MARKER=$HOME/ml-data/rl-2048/MAIN_RUNS_COMPLETE

SLICE_SECS="${SLICE_SECS:-7200}"    # max continuous lock hold
YIELD_SECS="${YIELD_SECS:-240}"     # window for siblings to grab the lock between slices
POLL_SECS="${POLL_SECS:-60}"        # lock poll interval
STALE_SECS="${STALE_SECS:-1800}"    # owner pid must be dead this long before we clear

RUN_NAMES="td_seed0 td_seed1 td_seed2 ppo_seed0 ppo_seed1 ppo_seed2"
SESSIONS="td_s0 td_s1 td_s2 ppo_s0 ppo_s1 ppo_s2"

log() { echo "$(date '+%F %T') $*" >> "$QLOG"; }

run_done() {  # $1 = run dir name, e.g. td_seed0
  local last
  last=$(ls "$RUNS_DIR/$1" 2>/dev/null | grep -E '^ckpt_[0-9]+\.pt$' | sort | tail -1 | tr -dc '0-9')
  [ -n "$last" ] && [ "$((10#$last))" -ge "$STEPS" ]
}

all_done() {
  local r
  for r in $RUN_NAMES; do run_done "$r" || return 1; done
  return 0
}

n_done() {
  local r n=0
  for r in $RUN_NAMES; do run_done "$r" && n=$((n + 1)); done
  echo "$n"
}

we_own_lock() {
  grep -q "\"pid\": $$" "$LOCK/owner.json" 2>/dev/null
}

release_lock() {
  if we_own_lock; then
    rm -rf "$LOCK"
    log "lock released"
  fi
}

stop_runs() {
  local s
  for s in $SESSIONS; do
    tmux kill-session -t "$s" 2>/dev/null
  done
  sleep 5
  # Backstop for any python that survived its session teardown. The patterns are
  # qualified by this project's checkpoint dir so they can never match a trainer
  # belonging to another checkout or project.
  pkill -f "scripts/03_train_ppo.py.*ml-data/rl-2048" 2>/dev/null
  pkill -f "scripts/04_train_td.py.*ml-data/rl-2048" 2>/dev/null
  sleep 2
}

cleanup() {
  trap - EXIT
  log "queue runner exiting (trap); stopping runs and releasing lock if held"
  stop_runs
  release_lock
  exit 0
}
# EXIT and HUP are trapped too, so an abnormal shell exit cannot leave the six
# training sessions running against a lock whose owner pid is dead.
trap cleanup INT TERM HUP EXIT

wait_acquire() {
  local owner_pid first_dead=0 now
  until mkdir "$LOCK" 2>/dev/null; do
    # Other jobs holding this lock may name their pid file something other than
    # owner.json, so the stale check reads any json inside the lock directory.
    owner_pid=$(cat "$LOCK"/*.json 2>/dev/null | sed -n 's/.*"pid": *\([0-9]*\).*/\1/p' | head -1)
    if [ -n "$owner_pid" ] && kill -0 "$owner_pid" 2>/dev/null; then
      first_dead=0
    else
      now=$(date +%s)
      if [ "$first_dead" -eq 0 ]; then
        first_dead=$now
        log "lock owner pid ${owner_pid:-unknown} not running; will clear if still dead in ${STALE_SECS}s"
      elif [ $((now - first_dead)) -ge "$STALE_SECS" ]; then
        log "lock owner pid ${owner_pid:-unknown} dead for ${STALE_SECS}s; clearing stale lock"
        rm -rf "$LOCK"
        first_dead=0
        continue
      fi
    fi
    sleep "$POLL_SECS"
  done
  printf '{"project": "rl-2048", "pid": %d, "acquired_at": %d}\n' "$$" "$(date +%s)" \
    > "$LOCK/owner.json"
  log "lock acquired"
}

mkdir -p "$RUNS_DIR" "$(dirname "$QLOG")"
log "queue runner started (pid $$): budget $STEPS, slice ${SLICE_SECS}s, yield ${YIELD_SECS}s, done $(n_done)/6"

while ! all_done; do
  wait_acquire

  # Keep the machine from idle-sleeping while we hold the lock (best effort).
  caffeinate -i &
  CAFF_PID=$!

  bash "$REPO/scripts/07_train_main.sh" "$STEPS" "$RUNS_DIR" >> "$QLOG" 2>&1
  log "slice started, $(n_done)/6 runs complete so far"

  SLICE_START=$SECONDS
  while [ $((SECONDS - SLICE_START)) -lt "$SLICE_SECS" ] && ! all_done; do
    sleep 60
  done

  stop_runs
  kill "$CAFF_PID" 2>/dev/null
  log "slice ended after $((SECONDS - SLICE_START))s, $(n_done)/6 runs complete"
  release_lock

  all_done && break
  sleep "$YIELD_SECS"
done

touch "$DONE_MARKER"
log "ALL SIX RUNS COMPLETE at budget $STEPS; done marker written to $DONE_MARKER"
