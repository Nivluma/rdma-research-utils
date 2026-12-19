#!/bin/bash
# run_probe.sh - coordinator-run, read-only MXFP4 expert redundancy probe (phase2/basis).
#
# Usage (from a physical copy of phase2/basis on the Mac, under a guarded experiment dir):
#   ./run_probe.sh OUT_DIR [quick|standard|wide] [MODEL_DIR]
#
# - Reads only checkpoint metadata, shard headers and the sampled expert tensors (pread, O_RDONLY).
# - Writes only inside OUT_DIR (binary, plan, JSON, markdown). Refuses OUT_DIR inside MODEL_DIR.
# - No network, no installs, no launchers, no Metal, no other model. C++17 + python3 stdlib only.
# - Bounded: --max-read-gib, --max-mem-gib and --deadline-s per preset (see table in README.md).
# The caller is responsible for the cluster lock and guard wrapper used for any Mac job.
set -euo pipefail
OUT=${1:?usage: run_probe.sh OUT_DIR [quick|standard|wide] [MODEL_DIR]}
PRESET=${2:-standard}
MODEL=${3:-/models/deepseek-v41-flash-1214}
HERE=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)
MODEL=$(cd "$MODEL" && pwd -P)
case "$OUT/" in "$MODEL"/*) echo "refusing: OUT_DIR inside MODEL_DIR" >&2; exit 2;; esac
THREADS=${THREADS:-$( (sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 4) | head -1)}

case "$PRESET" in
  quick)    LAYERS=0,20,39;           K=4; STAGES=lossless,dedup,pairs,neurons;                     EXTRA=(--samples 32);          DEADLINE=600;  READ=1; MEM=2 ;;
  standard) LAYERS=0,3,10,20,30,39;   K=8; STAGES=lossless,dedup,pairs,neurons,spectrum,subspace;   EXTRA=(--samples 64 --spectrum-experts 1 --subspace-rank 256 --subspace-big 1024,2048); DEADLINE=3600; READ=2; MEM=3 ;;
  wide)     LAYERS=$(seq -s, 0 39);   K=4; STAGES=lossless,dedup;                                    EXTRA=(--samples 8);           DEADLINE=900;  READ=4; MEM=2 ;;
  *) echo "unknown preset $PRESET" >&2; exit 2;;
esac
# Test-only overrides (synthetic fake checkpoints): LAYERS_OVERRIDE, K_OVERRIDE, PLAN_ARGS.
LAYERS=${LAYERS_OVERRIDE:-$LAYERS}; K=${K_OVERRIDE:-$K}
read -r -a PLAN_EXTRA <<< "${PLAN_ARGS:-}"

{
  echo "date $(date -u +%FT%TZ) preset $PRESET threads $THREADS"
  echo "model $MODEL"
  shasum -a 256 "$HERE"/basis_probe.cpp "$HERE"/probe_plan.py "$HERE"/analyze_probe.py "$HERE"/breakeven.py 2>/dev/null || sha256sum "$HERE"/*.cpp "$HERE"/*.py
} | tee "$OUT/run-$PRESET.txt"

c++ -std=c++17 -O3 -pthread "$HERE/basis_probe.cpp" -o "$OUT/basis_probe"
python3 -B "$HERE/probe_plan.py" --model-dir "$MODEL" --out "$OUT/plan-$PRESET.tsv" --layers "$LAYERS" \
  --experts-per-layer "$K" --seed 1214 --max-read-gib "$READ" $( [ "$PRESET" = wide ] && echo --no-shared ) ${PLAN_EXTRA[@]+"${PLAN_EXTRA[@]}"} | tee -a "$OUT/run-$PRESET.txt"
START=$(date +%s)
"$OUT/basis_probe" --plan "$OUT/plan-$PRESET.tsv" --out "$OUT/probe-$PRESET.json" --stages "$STAGES" \
  --threads "$THREADS" --max-read-gib "$READ" --max-mem-gib "$MEM" --deadline-s "$DEADLINE" "${EXTRA[@]}" \
  2> >(tee -a "$OUT/run-$PRESET.txt" >&2)
echo "probe_wall_s $(( $(date +%s) - START ))" | tee -a "$OUT/run-$PRESET.txt"
python3 -B "$HERE/analyze_probe.py" "$OUT/probe-$PRESET.json" --md "$OUT/summary-$PRESET.md" --verdict-json "$OUT/verdict-$PRESET.json"
python3 -B "$HERE/breakeven.py" --probe-json "$OUT/probe-$PRESET.json" > "$OUT/breakeven-$PRESET.md"
shasum -a 256 "$OUT"/*-"$PRESET".* 2>/dev/null | tee -a "$OUT/run-$PRESET.txt" || true
cat "$OUT/summary-$PRESET.md"
