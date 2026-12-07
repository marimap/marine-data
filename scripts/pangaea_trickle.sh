#!/usr/bin/env bash
# PANGAEA trickle (r21): after the plan-C build's PANGAEA per-image process has exited, keep
# fetching the child-dataset images the build did not get -- slowly, for a later release.
#
#   nohup scripts/pangaea_trickle.sh >> "$T/logs/trickle.log" 2>&1 &    (resume = the same line)
#
# Env: POOL_OUT (the build, read-only; default ~/.cache/marinedata/pool-c),
#      TRICKLE_DIR (T; default ~/.cache/marinedata/pangaea-trickle), TOTAL_CAP_BYTES (420e9),
#      MIN_HEADROOM_BYTES (10e9), WAIT_POLL_S (300), PROGRESS_EVERY_S (3600), PASS_PAUSE_S (600).
# Never writes into $POOL_OUT. D11: <= 1 req/s across *.pangaea.de, ONE PANGAEA process at a time
# (this script starts none until the build's has exited and no other PANGAEA fetch is alive).
# Stop: touch $T/STOP. Done: $T/DONE. Wire cap: TOTAL_CAP - sum of the build's ledgers; r22: the
# fetch re-reads it hourly (--total-cap-bytes), because the build keeps spending while this runs.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${POOL_OUT:-$HOME/.cache/marinedata/pool-c}
T=${TRICKLE_DIR:-$HOME/.cache/marinedata/pangaea-trickle}
SRC=pangaea-roelfsema-pool
MD="$REPO/.venv/bin/marinedata"
PY="$REPO/.venv/bin/python"
TOTAL_CAP=${TOTAL_CAP_BYTES:-420000000000}
HEADROOM=${MIN_HEADROOM_BYTES:-10000000000}
POLL=${WAIT_POLL_S:-300}
EVERY=${PROGRESS_EVERY_S:-3600}
PAUSE=${PASS_PAUSE_S:-600}
mkdir -p "$T/logs"
cd "$REPO" || exit 2
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# keep the Mac awake (on AC power only: -s); re-exec once under caffeinate
if [ -z "${TRICKLE_CAFFEINATED:-}" ] && command -v caffeinate > /dev/null 2>&1; then
  TRICKLE_CAFFEINATED=1 exec caffeinate -is bash "$0" "$@"
fi

if [ -f "$T/PID" ]; then
  old=$(cat "$T/PID" 2> /dev/null)
  if [ -n "$old" ] && [ "$old" != "$$" ] && kill -0 "$old" 2> /dev/null \
    && ps -o command= -p "$old" 2> /dev/null | grep -q pangaea_trickle; then
    log "trickle already running (pid $old): not starting a second"; exit 0
  fi
fi
echo $$ > "$T/PID"
[ -e "$T/DONE" ] && { log "T/DONE exists: nothing left"; exit 0; }

build_pid() { awk '$2=="download.pangaea.de"{print $1}' "$OUT/PIDS" 2> /dev/null | head -1; }
pangaea_busy() { # the build's PANGAEA process, or any other PANGAEA fetch
  bp=$(build_pid)
  [ -n "$bp" ] && kill -0 "$bp" 2> /dev/null && { echo "build pid $bp"; return 0; }
  pgrep -f "pool fetch.*(--source|--source=)[ =]?$SRC" > /dev/null 2>&1 && { echo "another PANGAEA fetch"; return 0; }
  return 1
}

# --- 1. wait for the build's PANGAEA per-image process (kill -0 every 5 min)
announced=""
while why=$(pangaea_busy); do
  [ -e "$T/STOP" ] && { log "STOP while waiting"; exit 0; }
  [ -z "$announced" ] && log "waiting for the build's PANGAEA process to exit ($why); poll ${POLL}s" && announced=1
  sleep "$POLL"
done
[ -e "$T/STOP" ] && { log "STOP present: not starting"; exit 0; }
log "build PANGAEA process has exited; starting"

# --- 2. wire cap = total cap - the build's ledger total (read now)
BUILD_WIRE=$("$PY" -I - "$OUT" << 'PYEOF'
import json, pathlib, sys
print(sum(int(json.loads(p.read_text()).get("wire_bytes", 0)) for p in pathlib.Path(sys.argv[1]).glob("fetch-ledger-*.json")))
PYEOF
) || { log "cannot read the build ledgers"; exit 2; }
CAP=$((TOTAL_CAP - BUILD_WIRE))
log "wire: build ledgers $BUILD_WIRE B, cap for the trickle $CAP B (total $TOTAL_CAP)"
if [ "$CAP" -lt "$HEADROOM" ]; then
  log "refusing to start: cap under $HEADROOM B"; echo "cap $CAP B < headroom $HEADROOM B" > "$T/REFUSED"; exit 3
fi
rm -f "$T/REFUSED"
[ -f "$T/harvest-policy.json" ] || cp "$OUT/harvest-policy.json" "$T/harvest-policy.json" || exit 2

ARGS=(--selection "$OUT/selection/fetch-rows.parquet" --out "$T" --build-dir "$OUT" --source "$SRC"
  --max-bytes "$CAP" --total-cap-bytes "$TOTAL_CAP" --max-side 1024 --jpeg-quality 90 --min-free-gb 30 --no-pid-deadline
  --stop-file "$T/STOP" --recall-window 0 --revisit-after 600 --specs registry/ingest-specs)

status() { "$MD" pool fetch-perimage "${ARGS[@]}" --status-only 2> /dev/null; }

progress() { # writes T/PROGRESS.md from the status JSON and the hourly samples
  st=$(status) || return 0
  "$PY" -I - "$T" "$st" "$(date +%s)" << 'PYEOF'
import json, pathlib, sys
t = pathlib.Path(sys.argv[1]); s = json.loads(sys.argv[2]); now = int(sys.argv[3])
smp = t / "samples.tsv"
rows = [tuple(map(int, l.split())) for l in smp.read_text().splitlines()] if smp.is_file() else []
rows.append((now, s["fetched"]))
smp.write_text("".join(f"{a} {b}\n" for a, b in rows))
old = [r for r in rows if r[0] <= now - 86400]
base = old[-1] if old else rows[0]
span = now - base[0]
per_day = (s["fetched"] - base[1]) * 86400 / span if span >= 3600 else None
eta = f"{s['remaining'] / per_day:.0f} days" if per_day else "n/a"
rate = f"{per_day:.0f}" if per_day is not None else "n/a (under 1 h of samples)"
(t / "PROGRESS.md").write_text(
    "# PANGAEA trickle progress\n\n"
    f"- updated: {__import__('time').strftime('%FT%TZ', __import__('time').gmtime(now))}\n"
    f"- fetched: {s['fetched']} of {s['total']}; remaining: {s['remaining']}\n"
    f"- images/day (last 24 h or since start): {rate}; ETA: {eta}\n"
    f"- wire used: {s['wire_bytes'] / 1e9:.2f} GB of cap {s['cap'] / 1e9:.1f} GB\n"
    f"- last error: {s['last_error'] or 'none'}\n"
)
PYEOF
}

remaining() { status | "$PY" -I -c 'import json,sys; print(json.load(sys.stdin)["remaining"])'; }

# --- 3. passes: one `pool fetch-perimage` at a time, progress every hour, resumable
bad=0
while :; do
  [ -e "$T/STOP" ] && { log "STOP: stopped cleanly"; progress; exit 0; }
  if why=$(pangaea_busy); then log "another PANGAEA process alive ($why): waiting"; sleep "$POLL"; continue; fi
  left=$(remaining) || { log "status failed"; exit 2; }
  if [ "$left" = 0 ]; then date -u +%FT%TZ > "$T/DONE"; progress; log "nothing left: DONE"; exit 0; fi
  progress
  log "pass start: $left rows left"
  "$MD" pool fetch-perimage "${ARGS[@]}" >> "$T/logs/fetch.log" 2>&1 &
  fp=$!
  echo "$fp" > "$T/FETCH_PID"
  waited=0
  while kill -0 "$fp" 2> /dev/null; do
    sleep 60; waited=$((waited + 60))
    if [ "$waited" -ge "$EVERY" ]; then progress; waited=0; fi
  done
  wait "$fp"; rc=$?
  rm -f "$T/FETCH_PID"
  log "pass ended rc=$rc"
  progress
  [ -e "$T/STOP" ] && { log "STOP: stopped cleanly"; exit 0; }
  used=$(status | "$PY" -I -c 'import json,sys; d=json.load(sys.stdin); print(int(d["wire_bytes"]>=d["cap"]))')
  if [ "$used" = 1 ]; then echo "wire cap reached" > "$T/CAP_REACHED"; log "wire cap reached: stopping"; exit 0; fi
  if [ "$rc" -ge 2 ]; then
    bad=$((bad + 1))
    [ "$bad" -ge 3 ] && { log "3 broken passes in a row (rc $rc): stopping; see $T/logs/fetch.log"; exit 4; }
    sleep 3600
  else
    bad=0; sleep "$PAUSE"
  fi
done
