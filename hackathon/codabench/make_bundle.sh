#!/usr/bin/env bash
# Build the Codabench competition bundle: dist/reefsupport-hackathon-v0-bundle.zip
#   ./make_bundle.sh [--allow-placeholder]
# The hidden-test reference never lives in git: when $REF_SRC/points.parquet exists it is converted
# into codabench/reference_t1 and reference_t4 (git-ignored) at bundle time by build_reference.py.
# Refuses to build while reference_t1 / reference_t4 still hold the header-only placeholder labels,
# unless --allow-placeholder (dry-run bundle). reference_t3 may stay a placeholder: the T3 phase
# opens in week 2. Upload the zip at codabench.org > Benchmarks.
# Env: REF_SRC (default: the HK-3 hidden/reference dir), T1_CLASSES, HIDDEN_META, TRAIN_ROOT.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
hack="$(cd "$here/.." && pwd)"
dist="$here/dist"
allow=0; [[ "${1:-}" == "--allow-placeholder" ]] && allow=1

S="$HOME/.claude-state/sessions/2026-10-06-hackathon"
REF_SRC="${REF_SRC:-$S/hidden/reference}"
if [[ -f "$REF_SRC/points.parquet" ]]; then
  py=(python3); command -v uv >/dev/null && py=(uv run --project "$hack" python)
  mkdir -p "$dist"
  "${py[@]}" "$here/build_reference.py" --src "$REF_SRC" --classes "${T1_CLASSES:-$S/t1_classes.json}" \
    --out "$here/reference_t1" "$here/reference_t4" \
    --hidden-meta "${HIDDEN_META:-$S/hidden/package/t1-hidden-test/metadata.parquet}" \
    --test-points-out "$dist/test_points_t1.csv" --train-root "${TRAIN_ROOT:-$S/out}"
fi

for t in t1 t4; do  # git-ignored dirs: a fresh clone has no labels, so write the header-only stub
  [[ -f "$here/reference_$t/reference.csv" ]] || printf 'image_id,point_id,x,y,label\n' > "$here/reference_$t/reference.csv"
  [[ -f "$here/reference_$t/classes.json" ]] || echo '{"classes": []}' > "$here/reference_$t/classes.json"
  rows=$(($(wc -l < "$here/reference_$t/reference.csv") - 1))
  if [[ $rows -lt 1 && $allow -eq 0 ]]; then
    echo "reference_$t/reference.csv is still the placeholder (no rows). Fill it, or pass --allow-placeholder." >&2
    exit 1
  fi
done

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
cp "$here/competition.yaml" "$here/logo.png" "$stage/"
cp -R "$here/pages" "$stage/pages"
for t in t1 t3 t4; do
  cp -R "$here/reference_$t" "$stage/reference_$t"
  mkdir -p "$stage/scoring_$t"
  cp "$here/scoring_program/score.py" "$here/scoring_program/metadata.yaml" "$stage/scoring_$t/"
  cp -R "$hack/scoring" "$stage/scoring_$t/scoring"
done
# starting kit: sample files + the starter code, as one downloadable zip
mkdir -p "$stage/starting_kit"
cp "$here"/starting_kit/sample_* "$stage/starting_kit/"
[[ -f "$dist/test_points_t1.csv" ]] && cp "$dist/test_points_t1.csv" "$stage/starting_kit/"
kit="$(mktemp -d)"
mkdir -p "$kit/hackathon"
cp -R "$hack/starter" "$hack/scoring" "$hack/README.md" "$hack/pyproject.toml" "$kit/hackathon/"
(cd "$kit" && zip -qr "$stage/starting_kit/reefsupport-hackathon-starter.zip" hackathon \
  -x '*/__pycache__/*' '*.pyc')
rm -rf "$kit"
find "$stage" -name __pycache__ -prune -exec rm -rf {} +

mkdir -p "$dist"
rm -f "$dist/reefsupport-hackathon-v0-bundle.zip"
(cd "$stage" && zip -qr "$dist/reefsupport-hackathon-v0-bundle.zip" .)
echo "built $dist/reefsupport-hackathon-v0-bundle.zip"
unzip -l "$dist/reefsupport-hackathon-v0-bundle.zip" | tail -1
