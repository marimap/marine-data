#!/usr/bin/env bash
# Plan-C pretrain-pool build (r14): fetch (one process per download host, in parallel) ->
# merge status -> `pool assemble` (SSCD dedup + privacy) -> `release build --configs pretrain-pool`
# -> `release gate --pool` -> OUT/SUMMARY.md + OUT/DONE. Re-running resumes every stage.
#
#   nohup scripts/pool_build_c.sh > "$OUT/logs/run.log" 2>&1 &
#
# Env: POOL_OUT (default ~/.cache/marinedata/pool-c), WT_HYGIENE (disk preflight tool).
# Needs in $OUT: selection/fetch-rows.parquet, metadata-r3/, metadata-r6/ (copied from the
# selection run). No uploads. Wire cap 420 GB in total (approved 2026-11-13), split per source below.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${POOL_OUT:-$HOME/.cache/marinedata/pool-c}
W=${WEIGHTS:-$HOME/.cache/marinedata/weights}
HYG=${WT_HYGIENE:-$HOME/.claude-state/bin/wt-hygiene}
MD="$REPO/.venv/bin/marinedata"
PY="$REPO/.venv/bin/python"
LOGS="$OUT/logs"
mkdir -p "$LOGS"
cd "$REPO" || exit 2
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

if [ -x "$HYG" ]; then
  "$HYG" preflight || { log "preflight refused (LOW/STOP): create nothing"; exit 2; }
else
  log "no wt-hygiene at $HYG: refusing to start a 420 GB run unchecked"; exit 2
fi
for f in "$OUT/selection/fetch-rows.parquet" "$OUT/metadata-r3" "$OUT/metadata-r6"; do
  [ -e "$f" ] || { log "missing $f"; exit 2; }
done
rm -f "$OUT/DONE" "$OUT/FAILED"

# --- 0. harvest policy rows for every download host (pool fetch refuses a host without one)
if [ ! -f "$OUT/harvest-policy.json" ]; then
  for s in sweet-corals-pool ncrmp-pacific-pool pangaea-roelfsema-pool belize-deac-pool \
    seatizen-sessions; do
    "$MD" harvest policy "registry/ingest-specs/$s.yaml" --out "$OUT/harvest-policy.json" \
      >> "$LOGS/harvest-policy.log" 2>&1 || { log "harvest policy failed for $s"; exit 2; }
  done
fi

# --- 1. fetch: one nohup process per download host; hf runs its two sources one after the other.
# A process of an earlier run that is still alive (a `pool fetch` for that host, listed in
# $OUT/PIDS) is ADOPTED: no second process is started for its host; it is polled with kill -0.
FETCH="$MD pool fetch --selection $OUT/selection/fetch-rows.parquet --out $OUT \
--max-side 1024 --jpeg-quality 90 --min-free-gb 30"
OLD=$(cat "$OUT/PIDS" 2>/dev/null || true)
NEWPIDS=""
LAUNCHED=""
ADOPTED=""
host_sources() { # host -> grep pattern for its --source arguments
  case $1 in
    huggingface.co) echo 'source (sweet-corals-pool|ncrmp-pacific-pool)' ;;
    download.pangaea.de) echo 'source pangaea-roelfsema-pool' ;;
    dataverse.harvard.edu) echo 'source belize-deac-pool' ;;
    zenodo.org) echo 'source seatizen-sessions' ;;
    *) echo 'source NO-SUCH-HOST' ;;
  esac
}
adopt() { # host [needle] -> pid of a live `pool fetch` for that host from the old PIDS, or nothing
  pat=$(host_sources "$1")
  need=${2:-pool fetch}
  printf '%s\n' "$OLD" | while read -r opid ohost _; do
    [ "$ohost" = "$1" ] || continue
    kill -0 "$opid" 2>/dev/null || continue
    ps -o command= -p "$opid" 2>/dev/null | grep -E "$need" | grep -Eq -- "--$pat" \
      && echo "$opid" && break
  done
}
launch() { # host log cmd...
  host=$1; lg=$2; shift 2
  if [ "$host" = download.pangaea.de ]; then apid=$(adopt "$host" "pool fetch-perimage")
  else apid=$(adopt "$host"); fi
  if [ -n "$apid" ]; then
    NEWPIDS="$NEWPIDS$apid $host $lg
"
    ADOPTED="$ADOPTED $apid"
    log "adopted running fetch for $host (pid $apid)"
    return
  fi
  nohup bash -c "$*" >> "$lg" 2>&1 &
  NEWPIDS="$NEWPIDS$! $host $lg
"
  LAUNCHED="$LAUNCHED $!"
}
# per-source wire caps (decimal GB). Projected wire (r15 table): sweet 122 + ncrmp 33.5 + pangaea
# 953063 ~20 (27 zips ~220, only this one is left) + belize 26.3 + seatizen 15,000 x 3.95 MB = 59
# -> ~261 GB; caps below add up to 321 GB, under the 420 GB approval.
# r22: ncrmp cap 35 -> 38 GB: its 32 tar shards are 31.37 GB on the Hub (tree API, 2026-11-14);
# the extra 6.6 GB covers a shard re-read after an outage. The hf process exits with the WORST
# of its two sources (a `a; b` list would report only b's code).
launch huggingface.co "$LOGS/fetch-hf.log" \
  "$FETCH --source sweet-corals-pool --max-bytes 130GB; r1=\$?; \
$FETCH --source ncrmp-pacific-pool --max-bytes 38GB; r2=\$?; \
[ \$r1 -gt \$r2 ] && exit \$r1; exit \$r2"
# r17: the 26 child datasets have no allfiles.zip, so PANGAEA runs per image (paced, one at a
# time) AFTER the zip-route process for 953063 (if one is still alive) has exited. The deadline
# is "every other fetch exited + 6 h"; rows left are excluded `pangaea_deadline` (resumable).
# r20: no zip retry any more (the 953063 leftovers are excluded `stream_dropped`); REVISIT_AFTER (s, default 600).
# r19: RECALL_WINDOW=N (env, default 0) keeps N 503'd rows waiting while the next are asked for.
# r18: 953063 (zip route) is retried first for its 528 timed-out rows (cap 63 GB counts the 17.2 GB
# already spent; written members are skipped), then per image. Caps (decimal GB): hf 130 + 35,
# dataverse 28, zenodo 68, pangaea zip 63, pangaea per-image 96 = 420 <= 420.
# r22: never launch a PANGAEA fetch while the trickle (T) is alive: D11 allows ONE PANGAEA process.
# The rows the build did not fetch are then excluded below as `pangaea_trickle` (counted).
T=${TRICKLE_DIR:-$HOME/.cache/marinedata/pangaea-trickle}
trickle_live() {
  tp=$(cat "$T/PID" 2> /dev/null) || return 1
  [ -n "$tp" ] && kill -0 "$tp" 2> /dev/null \
    && ps -o command= -p "$tp" 2> /dev/null | grep -q pangaea_trickle
}
TRICKLE_LIVE=0
if trickle_live; then
  TRICKLE_LIVE=1
  log "PANGAEA trickle is alive (pid $(cat "$T/PID")): the build starts no PANGAEA fetch"
else
  ZIPPID=$(adopt download.pangaea.de "pool fetch --selection")  # an old zip-route process
  launch download.pangaea.de "$LOGS/fetch-pangaea-perimage.log" \
    "while [ -n '$ZIPPID' ] && kill -0 '$ZIPPID' 2>/dev/null; do sleep 30; done; \
  exec $MD pool fetch-perimage --selection $OUT/selection/fetch-rows.parquet --out $OUT \
  --source pangaea-roelfsema-pool --max-bytes 96GB --max-side 1024 --jpeg-quality 90 \
  --min-free-gb 30 --pids-file $OUT/PIDS --deadline-grace-hours 6 \
  --recall-window ${RECALL_WINDOW:-0} --revisit-after ${REVISIT_AFTER:-600}"
fi
launch dataverse.harvard.edu "$LOGS/fetch-dataverse.log" \
  "exec $FETCH --source belize-deac-pool --max-bytes 28GB"
launch zenodo.org "$LOGS/fetch-zenodo.log" \
  "exec $FETCH --source seatizen-sessions --max-bytes 68GB"
printf '%s' "$NEWPIDS" > "$OUT/PIDS"
log "fetch: $(wc -l < "$OUT/PIDS") processes ($(echo $LAUNCHED | wc -w) launched, $(echo $ADOPTED | wc -w) adopted; see $OUT/PIDS)"

# adopted processes are not our children: poll kill -0 every 60 s, at most 72 h
polls=0
for apid in $ADOPTED; do
  while kill -0 "$apid" 2>/dev/null; do
    if [ "$polls" -ge 4320 ]; then
      log "adopted pid $apid still running after 72 h: stopped polling; re-run to wait again"
      echo "adopted fetch pid $apid still running after 72 h" > "$OUT/FAILED"; exit 8
    fi
    sleep 60; polls=$((polls + 1))
  done
  log "adopted pid $apid exited"
done

codes=""
bad=0
while read -r pid host _; do
  case " $LAUNCHED " in
    *" $pid "*) wait "$pid"; rc=$? ;;
    *) rc=0 ;;  # adopted: the exit code is not observable; its rows are judged from the status
  esac
  codes="$codes $host=$rc"
  [ "$rc" -le 1 ] || bad=1   # 1 = some rows failed (recorded per row); >= 2 = the process broke
done < "$OUT/PIDS"
log "fetch exited:$codes"
if [ "$TRICKLE_LIVE" = 1 ]; then
  "$PY" -I -m marinedata.pool_trickle_exclude "$OUT" >> "$LOGS/trickle-exclude.log" 2>&1 \
    || { echo "pangaea_trickle exclusion" > "$OUT/FAILED"; exit 9; }
  log "pangaea_trickle: $(tail -1 "$LOGS/trickle-exclude.log")"
fi
echo "$codes" > "$OUT/fetch-exit-codes.txt"
if [ "$bad" -ne 0 ]; then
  log "a fetch process broke (exit >= 2); not assembling. Re-run to resume."
  echo "fetch:$codes" > "$OUT/FAILED"; exit 3
fi

# --- 2. merge status, zero-fetch guard, assemble (SSCD dedup/decon + privacy + post-fetch caps)
"$PY" -c "
import json, sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from marinedata.pool_fetch import merge_status
from marinedata.pool_zero_guard import zero_fetch_verdict
out = Path('$OUT')
print('merged rows:', merge_status(out))
rows = pq.read_table(out / 'fetch-status.parquet').to_pylist()
sel = pq.read_table(out / 'selection' / 'fetch-rows.parquet', columns=['source_id']).to_pylist()
v = zero_fetch_verdict(rows, dict(Counter(r['source_id'] for r in sel)))
print(json.dumps(v, sort_keys=True))
(out / 'zero-fetch-verdict.json').write_text(json.dumps(v, indent=1, sort_keys=True))
if v['excluded']:
    print('EXCLUDED (reported, not a halt):', v['excluded'])
sys.exit(1 if v['halt'] else 0)
" || { echo "merge: a source has no fetch status or nothing fetched (see zero-fetch-verdict.json)" > "$OUT/FAILED"; log "nothing fetched"; exit 4; }

log "assemble"
"$MD" pool assemble --pool-dir "$OUT" \
  --metadata "$OUT/metadata-r6" --metadata "$OUT/metadata-r3" \
  --eval-images "$HOME/.cache/marinedata/coralscapes/images" \
  --heldout-keys "$OUT/metadata-r3/heldout-keys.txt" \
  --embedding sscd --weights "$W/sscd_disc_mixup.torchscript.pt" \
  --face-weights "$W/face_detection_yunet_2023mar.onnx" --person-weights "$W" \
  > "$OUT/assemble.json" 2> "$LOGS/assemble.err" || { echo assemble > "$OUT/FAILED"; exit 5; }

# The card builder reads OUT/plan.yaml: keep it an exact copy of the registry plan.
cp "$REPO/registry/pool-plans/plan-c.yaml" "$OUT/plan.yaml" || { echo plan > "$OUT/FAILED"; exit 6; }
scripts/pool_check_plan_copy.sh "$OUT" "$REPO/registry/pool-plans/plan-c.yaml" \
  || { echo plan-copy > "$OUT/FAILED"; exit 6; }

log "release build"
"$MD" release build --release pool-c --configs pretrain-pool --pool-dir "$OUT" \
  --out "$OUT/build" > "$LOGS/build.log" 2>&1 || { echo build > "$OUT/FAILED"; exit 6; }

log "release gate"
mkdir -p "$OUT/gate"
"$MD" release gate --pool "$OUT" --release-dir "$OUT/gate" > "$LOGS/gate.log" 2>&1
grc=$?   # a failed gate is a verdict, not a crash: it goes into SUMMARY.md

"$PY" scripts/pool_build_c_summary.py "$OUT" --gates "$OUT/gate/GATES.json" \
  --exit-codes "$codes gate=$grc" || { echo summary > "$OUT/FAILED"; exit 7; }
date -u +%FT%TZ > "$OUT/DONE"
log "done (gate exit $grc)"
