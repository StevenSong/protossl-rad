#!/usr/bin/env bash
# Watches a training job for a stall and prints where every rank is when it stalls: each thread's kernel state and
# native + Python stack, and the GPUs' utilization. A hung NCCL collective otherwise only leaves Python stacks, which
# can't show the C++ threads (autograd, NCCL watchdog) a stuck rank is blocked in. pystack --native-all covers every
# thread, also those without Python state (NCCL watchdog, NCCL/CUDA internal threads), which py-spy (the fallback,
# if pystack fails) skips.
#
#   slurm/dump_on_stall.sh <progress file> <pid dir> <stall seconds> &
#
# Stalled = <progress file> (e.g. metrics.jsonl) not modified for <stall seconds> (counted from the start until it
# exists). Then dumps, again every 2 minutes while still stalled, at most 3 times per stall; any later write re-arms
# it. <pid dir> holds one file per rank, named after the rank, containing its PID. The ranks must allow this script's
# user to ptrace them (train_supproto --allow-ptrace; Yama ptrace_scope 1 otherwise allows only ancestors). Runs until
# killed.
set -uo pipefail

usage="usage: slurm/dump_on_stall.sh <progress file> <pid dir> <stall seconds>"
progress=${1:?$usage}
pids=${2:?$usage}
stall=${3:?$usage}
[[ $stall =~ ^[0-9]+$ ]] || { echo "$usage" >&2; exit 1; }
repeat=120
max_dumps=3
pystack=$(command -v pystack) || { echo "dump_on_stall: no pystack on PATH, not watching" >&2; exit 1; }
py_spy=$(command -v py-spy) || { echo "dump_on_stall: no py-spy on PATH, not watching" >&2; exit 1; }

dump() { # seconds stalled
  echo "=== dump_on_stall: no progress in $progress for $1 s, $(date -Is)"
  nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,power.draw,memory.used --format=csv
  local f rank pid t
  for f in "$pids"/*; do
    [[ -e $f ]] || continue
    rank=${f##*/}
    pid=$(<"$f")
    echo "=== dump_on_stall: rank $rank, pid $pid: threads (name state wait-channel)"
    for t in /proc/"$pid"/task/*; do
      echo "$(<"$t/comm") $(awk '{print $3}' "$t/stat") $(<"$t/wchan")"
    done 2>/dev/null | sort | uniq -c | sort -rn
    echo "=== dump_on_stall: rank $rank, pid $pid: pystack remote --native-all"
    if ! timeout 120 "$pystack" remote --native-all "$pid" 2>&1; then
      echo "=== dump_on_stall: rank $rank, pid $pid: pystack failed, py-spy dump --native"
      timeout 120 "$py_spy" dump --native --pid "$pid" 2>&1
    fi
  done
  echo "=== dump_on_stall: end of dump"
}

kill_tree() { # pid: its descendants, deepest first
  local c
  for c in $(pgrep -P "$1"); do
    kill_tree "$c"
    kill "$c" 2>/dev/null
  done
}
# On TERM also stop a running sleep, pystack or py-spy, which would otherwise hold the job log's pipe open.
trap 'kill_tree $$; exit 0' TERM
last=$(date +%s) # progress so far: the start
dumps=0
while true; do
  sleep 15 &
  wait $!
  if [[ -e $progress ]]; then
    m=$(stat -c %Y "$progress")
    if ((m > last)); then
      last=$m
      dumps=0
    fi
  fi
  idle=$(($(date +%s) - last))
  if ((dumps < max_dumps && idle >= stall + dumps * repeat)); then
    dump "$idle" &
    wait $!
    dumps=$((dumps + 1))
  fi
done
