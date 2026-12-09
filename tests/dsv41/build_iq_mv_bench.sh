#!/bin/bash
set -u
S=/home/cloud/nvme/strata-dsf-latest
OUT=${1:-/home/cloud/ac922_audit/p0_1/bench}
mkdir -p "$OUT"
cd "$S" || exit 1
NVCC=/usr/local/cuda/bin/nvcc
DEFS="-DSTRATA_DSV41_TQ_CPU=1 -DSTRATA_EXPERIMENTAL_SM60=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_PREFILL_MMQ=1 -DSTRATA_PREFILL_WS=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8"
INC="--options-file build-dsv41/CMakeFiles/strata-dsv41.dir/includes_CUDA.rsp"
FL="-O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_70,code=[compute_70,sm_70] $DEFS $INC"
BENCH=${BENCH:-$SRC/tests/dsv41/iq_mv_bench.cu}

for f in src/dsv41/ds4_iq.cu src/dsv41/ds4_tq.cu; do
  o="$OUT/$(basename $f).o"
  if [ -f "$o" ] && [ "$o" -nt "$S/$f" ]; then echo "skip $f"; continue; fi
  echo "compiling $f ..."
  $NVCC $FL -Xptxas -v -x cu -c "$f" -o "$o" 2> "$o.log" || { echo "FAILED $f"; grep -E 'error' "$o.log" | head -20; exit 1; }
done
echo "linking ..."
$NVCC $FL -x cu -c "$BENCH" -o "$OUT/iq_mv_bench.o" 2> "$OUT/bench.log" || { echo "FAILED bench"; grep -E 'error' "$OUT/bench.log" | head -30; exit 1; }
$NVCC -o "$OUT/iq_mv_bench" "$OUT/iq_mv_bench.o" "$OUT/ds4_iq.cu.o" "$OUT/ds4_tq.cu.o" >> "$OUT/bench.log" 2>&1 || { echo "FAILED link"; tail -20 "$OUT/bench.log"; exit 1; }
echo "built $OUT/iq_mv_bench"
