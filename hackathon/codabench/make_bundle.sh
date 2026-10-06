#!/usr/bin/env bash
# Build the Codabench competition bundle: dist/reefsupport-hackathon-v0-bundle.zip
#   ./make_bundle.sh [--allow-placeholder]
# Refuses to build while a reference_* folder still holds the header-only placeholder labels,
# unless --allow-placeholder (for a dry-run bundle). Upload the zip at codabench.org > Benchmarks.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
hack="$(cd "$here/.." && pwd)"
dist="$here/dist"
allow=0; [[ "${1:-}" == "--allow-placeholder" ]] && allow=1

for t in t1 t3 t4; do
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
