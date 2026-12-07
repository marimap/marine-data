#!/usr/bin/env bash
# Fails (exit 1) unless <pool dir>/plan.yaml exists and is byte-identical to the registry plan.
# Usage: pool_check_plan_copy.sh <pool dir> <registry plan yaml>   (the card builder reads the copy)
set -u
OUT=${1:?pool dir}
PLAN=${2:?registry plan}
[ -f "$OUT/plan.yaml" ] || { echo "plan copy missing: $OUT/plan.yaml" >&2; exit 1; }
cmp -s "$PLAN" "$OUT/plan.yaml" || { echo "plan copy differs from $PLAN" >&2; exit 1; }
