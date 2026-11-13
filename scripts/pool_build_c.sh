#!/usr/bin/env bash
# Plan-C pretrain-pool build (r14): fetch (one process per download host, in parallel) ->
# merge status -> `pool assemble` (SSCD dedup + privacy) -> `release build --configs pretrain-pool`
# -> `release gate --pool` -> OUT/SUMMARY.md + OUT/DONE. Re-running resumes every stage.
#
#   nohup scripts/pool_build_c.sh > "$OUT/logs/run.log" 2>&1 &
#
# Env: POOL_OUT (default ~/.cache/marinedata/pool-c), WT_HYGIENE (disk preflight tool).
# Needs in $OUT: selection/fetch-rows.parquet, metadata-r3/, metadata-r6/ (copied from the
# selection run). No uploads. Wire cap 450 GB in total, split per source below.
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

# --- 1. fetch: one nohup process per download host; hf runs its two sources one after the other
FETCH="$MD pool fetch --selection $OUT/selection/fetch-rows.parquet --out $OUT \
--max-side 1024 --jpeg-quality 90 --min-free-gb 30"
: > "$OUT/PIDS"
launch() { # host log cmd...
  host=$1; lg=$2; shift 2
  nohup bash -c "$*" > "$lg" 2>&1 &
  echo "$! $host $lg" >> "$OUT/PIDS"
}
# per-source wire caps (decimal GB), r13 expected wire + 15 %, scaled to 450 GB in total
launch huggingface.co "$LOGS/fetch-hf.log" \
  "$FETCH --source sweet-corals-pool --max-bytes 130GB; \
$FETCH --source ncrmp-pacific-pool --max-bytes 35GB"
launch download.pangaea.de "$LOGS/fetch-pangaea.log" \
  "exec $FETCH --source pangaea-roelfsema-pool --max-bytes 235GB --stream-max-missing 0.10"
launch dataverse.harvard.edu "$LOGS/fetch-dataverse.log" \
  "exec $FETCH --source belize-deac-pool --max-bytes 28GB"
launch zenodo.org "$LOGS/fetch-zenodo.log" \
  "exec $FETCH --source seatizen-sessions --max-bytes 19GB"
log "fetch started: $(wc -l < "$OUT/PIDS") processes (see $OUT/PIDS)"

codes=""
bad=0
while read -r pid host _; do
  wait "$pid"; rc=$?
  codes="$codes $host=$rc"
  [ "$rc" -le 1 ] || bad=1   # 1 = some rows failed (recorded per row); >= 2 = the process broke
done < "$OUT/PIDS"
log "fetch exited:$codes"
echo "$codes" > "$OUT/fetch-exit-codes.txt"
if [ "$bad" -ne 0 ]; then
  log "a fetch process broke (exit >= 2); not assembling. Re-run to resume."
  echo "fetch:$codes" > "$OUT/FAILED"; exit 3
fi

# --- 2. merge status, assemble (SSCD dedup/decon + privacy), build, gate
"$PY" -c "
import sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
from marinedata.pool_fetch import merge_status
print('merged rows:', merge_status(Path('$OUT')))
rows = pq.read_table(Path('$OUT') / 'fetch-status.parquet').to_pylist()
got = Counter(r['source_id'] for r in rows if r['status'] == 'fetched')
srcs = {r['source_id'] for r in rows}
print('fetched per source:', dict(got))
sys.exit(1 if any(got[s] == 0 for s in srcs) else 0)  # a source with nothing fetched: stop
" || { echo "merge: a source has no fetched rows" > "$OUT/FAILED"; log "nothing fetched"; exit 4; }

log "assemble"
"$MD" pool assemble --pool-dir "$OUT" \
  --metadata "$OUT/metadata-r6" --metadata "$OUT/metadata-r3" \
  --eval-images "$HOME/.cache/marinedata/coralscapes/images" \
  --heldout-keys "$OUT/metadata-r3/heldout-keys.txt" \
  --embedding sscd --weights "$W/sscd_disc_mixup.torchscript.pt" \
  --face-weights "$W/face_detection_yunet_2023mar.onnx" --person-weights "$W" \
  > "$OUT/assemble.json" 2> "$LOGS/assemble.err" || { echo assemble > "$OUT/FAILED"; exit 5; }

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
