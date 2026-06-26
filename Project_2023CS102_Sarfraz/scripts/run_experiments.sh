#!/usr/bin/env bash
# =============================================================================
# run_experiments.sh
#
# Measurement harness for the ENSO ensemble PDC project.
# Sweeps the full Section 8.1 experiment matrix and writes results to a CSV
# file ready for analysis and report documentation.
#
# What this script produces
# -------------------------
# results.csv  --  one row per (kernel, M, sigma, repetition, threads)
#                  with wall-clock timing, P(El Nino), and load-imbalance.
#
# CSV column layout:
#   kernel, M, sigma, seed, threads, p_el_nino, el_nino_count,
#   t_init, t_integrate, t_detect, t_aggregate, t_total,
#   thread_min, thread_max, imbalance_fraction
#
# Usage
# -----
#   chmod +x run_experiments.sh
#   ./run_experiments.sh
#
# Optional: override number of threads and repetitions
#   N_CORES=4 N_REPS=20 ./run_experiments.sh
#
# Requirements
# ------------
#   All four binaries must be compiled first:
#     gcc -O2 -Wall -std=c11 -o enso_sequential enso_sequential.c -lm
#     gcc -O2 -fopenmp -Wall -std=c11 -o enso_naive_static enso_naive_static.c -lm
#     gcc -O2 -fopenmp -Wall -std=c11 -o enso_cache_aligned_dynamic enso_cache_aligned_dynamic.c -lm
#     gcc -O2 -fopenmp -Wall -std=c11 -o enso_numa_striping enso_numa_striping.c -lm
#
# perf stat (optional)
# --------------------
#   If perf is installed and accessible:
#     sudo sysctl kernel.perf_event_paranoid=1
#   The script will auto-detect perf and run cache-miss profiling if available.
#   If perf is not available the script continues normally without it.
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Resolve directories relative to this script's location
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC_DIR="$PROJECT_ROOT/src"
RESULTS_DIR="$PROJECT_ROOT/results/raw_outputs"
BUILD_DIR="$PROJECT_ROOT/results/raw_outputs"   # binaries land here too

mkdir -p "$RESULTS_DIR"

# ---------------------------------------------------------------------------
# Configuration — override with env vars if needed
# ---------------------------------------------------------------------------
N_CORES="${N_CORES:-$(nproc)}"   # actual core count on this machine
N_REPS="${N_REPS:-20}"           # repetitions per cell (proposal: >=20)
OUTFILE="$RESULTS_DIR/results.csv"
PERF_OUTFILE="$RESULTS_DIR/perf_results.txt"

# Experiment matrix (Section 8.1)
M_VALUES=(500 2000 10000)
SIGMA_VALUES=(0.10 0.20)
CHUNK_VALUES=(1 8 32)            # cache-aligned-dynamic chunk-size sweep

# Thread counts to sweep: 1, 2, and max available
THREAD_COUNTS=(1 2 "$N_CORES")
# Deduplicate (e.g. if N_CORES=2, avoid running 2 twice)
THREAD_COUNTS=($(printf '%s\n' "${THREAD_COUNTS[@]}" | sort -nu))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log() { echo "[$(date '+%H:%M:%S')] $*"; }

check_binary() {
    if [[ ! -x "$RESULTS_DIR/$1" ]]; then
        echo "ERROR: $RESULTS_DIR/$1 not found or not executable."
        echo "       Compilation may have failed — check errors above."
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------
log "=== Compiling all source files ==="

log "  Compiling sequential..."
gcc -O2 -Wall -std=c11 \
    -o "$RESULTS_DIR/enso_sequential" \
    "$SRC_DIR/sequential/main_seq.c" \
    -lm

log "  Compiling naive_static (OpenMP)..."
gcc -O2 -fopenmp -Wall -std=c11 \
    -o "$RESULTS_DIR/enso_naive_static" \
    "$SRC_DIR/openmp/enso_naive_static.c" \
    -lm

log "  Compiling cache_aligned_dynamic (OpenMP)..."
gcc -O2 -fopenmp -Wall -std=c11 \
    -o "$RESULTS_DIR/enso_cache_aligned_dynamic" \
    "$SRC_DIR/openmp/enso_cache_aligned_dynamic.c" \
    -lm

log "  Compiling numa_striping (OpenMP)..."
gcc -O2 -fopenmp -Wall -std=c11 \
    -o "$RESULTS_DIR/enso_numa_striping" \
    "$SRC_DIR/openmp/enso_numa_striping.c" \
    -lm

log "  Compiling pthreads version..."
gcc -O2 -pthread -Wall -std=c11 \
    -o "$RESULTS_DIR/enso_pthreads" \
    "$SRC_DIR/pthreads/main_pth.c" \
    -lm

log "  Compiling MPI version..."
mpicc -O2 -Wall -std=c11 \
    -o "$RESULTS_DIR/enso_mpi" \
    "$SRC_DIR/mpi/main_mpi.c" \
    -lm

log "All binaries compiled to $RESULTS_DIR/"

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
log "Checking binaries..."
check_binary enso_sequential
check_binary enso_naive_static
check_binary enso_cache_aligned_dynamic
check_binary enso_numa_striping

# Change into the results dir so all relative ./binary calls work
cd "$RESULTS_DIR"

log "N_CORES=$N_CORES  N_REPS=$N_REPS"
log "Thread counts to sweep: ${THREAD_COUNTS[*]}"

# Detect perf
HAVE_PERF=0
if command -v perf &>/dev/null; then
    PARANOID=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo "99")
    if [[ "$PARANOID" -le 1 ]]; then
        HAVE_PERF=1
        log "perf available and accessible (paranoid=$PARANOID) -- will run cache-miss profiling."
    else
        log "perf found but perf_event_paranoid=$PARANOID (>1) -- hardware counters blocked."
        log "Run: sudo sysctl kernel.perf_event_paranoid=1  to enable."
        log "Continuing without perf cache-miss measurements."
    fi
else
    log "perf not found -- skipping cache-miss profiling."
    log "Install with: sudo apt install linux-tools-common linux-tools-generic"
fi

# ---------------------------------------------------------------------------
# Write CSV header
# ---------------------------------------------------------------------------
echo "kernel,M,sigma,seed,threads,p_el_nino,el_nino_count,\
t_init,t_integrate,t_detect,t_aggregate,t_total,\
thread_min,thread_max,imbalance_fraction" > "$OUTFILE"

# ---------------------------------------------------------------------------
# Helper: parse sequential output (no HARNESS_CSV line -- extract manually)
# ---------------------------------------------------------------------------
# FIX 1: P value is field $9 (not $5) in:
#   " P(El Nino | T_peak > 0.50 C) = 0.1700  (17 / 100 members)"
# FIX 2: COUNT extracted with grep -oP instead of broken awk -F'[(/]'
# FIX 3: Timing lines start with ONE leading space, not two ("^ Init" not "^  Init")
run_sequential() {
    local M=$1 SIGMA=$2 SEED=$3
    local OUTPUT
    OUTPUT=$(./enso_sequential "$M" "$SIGMA" "$SEED")

    local P COUNT T_INIT T_INT T_DET T_AGG T_TOT
    P=$(echo "$OUTPUT"      | grep "P(El Nino"    | awk '{print $9}')
    COUNT=$(echo "$OUTPUT"  | grep "P(El Nino"    | grep -oP '\(\K[0-9]+')
    T_INIT=$(echo "$OUTPUT" | grep "^ Init"        | awk '{print $3}')
    T_INT=$(echo "$OUTPUT"  | grep "^ Integrate"   | awk '{print $3}')
    T_DET=$(echo "$OUTPUT"  | grep "^ Detect"      | awk '{print $3}')
    T_AGG=$(echo "$OUTPUT"  | grep "^ Aggregate"   | awk '{print $3}')
    T_TOT=$(echo "$OUTPUT"  | grep "^ Total"       | awk '{print $3}')

    # sequential has no per-thread timing; output 0s for those columns
    echo "sequential,$M,$SIGMA,$SEED,1,$P,$COUNT,\
$T_INIT,$T_INT,$T_DET,$T_AGG,$T_TOT,\
$T_INT,$T_INT,0.0000"
}

# ---------------------------------------------------------------------------
# SECTION 1: Sequential baseline
# ---------------------------------------------------------------------------
log "=== Sequential baseline ==="
TOTAL_SEQ=$(( ${#M_VALUES[@]} * ${#SIGMA_VALUES[@]} * N_REPS ))
DONE=0
for M in "${M_VALUES[@]}"; do
    for SIGMA in "${SIGMA_VALUES[@]}"; do
        for REP in $(seq 1 "$N_REPS"); do
            run_sequential "$M" "$SIGMA" "$REP" >> "$OUTFILE"
            DONE=$(( DONE + 1 ))
        done
        log "  Sequential M=$M sigma=$SIGMA: $N_REPS reps done"
    done
done
log "Sequential baseline complete ($DONE rows)."

# ---------------------------------------------------------------------------
# SECTION 2: Naive-static OpenMP
# ---------------------------------------------------------------------------
log "=== Naive-static OpenMP ==="
for M in "${M_VALUES[@]}"; do
    for SIGMA in "${SIGMA_VALUES[@]}"; do
        for THREADS in "${THREAD_COUNTS[@]}"; do
            for REP in $(seq 1 "$N_REPS"); do
                ./enso_naive_static "$M" "$SIGMA" "$REP" "$THREADS" 2>&1 \
                    | grep "^HARNESS_CSV" \
                    | sed 's/^HARNESS_CSV/naive_static/' \
                    >> "$OUTFILE"
            done
            log "  Naive-static M=$M sigma=$SIGMA threads=$THREADS: $N_REPS reps done"
        done
    done
done
log "Naive-static complete."

# ---------------------------------------------------------------------------
# SECTION 3: Cache-aligned-dynamic (main matrix, chunk=8)
# ---------------------------------------------------------------------------
log "=== Cache-aligned-dynamic (chunk=8, main matrix) ==="
for M in "${M_VALUES[@]}"; do
    for SIGMA in "${SIGMA_VALUES[@]}"; do
        for THREADS in "${THREAD_COUNTS[@]}"; do
            for REP in $(seq 1 "$N_REPS"); do
                ./enso_cache_aligned_dynamic "$M" "$SIGMA" "$REP" "$THREADS" 8 2>&1 \
                    | grep "^HARNESS_CSV" \
                    | sed 's/^HARNESS_CSV/cache_dynamic_chunk8/' \
                    >> "$OUTFILE"
            done
            log "  Cache-dynamic M=$M sigma=$SIGMA threads=$THREADS chunk=8: $N_REPS reps done"
        done
    done
done

# Chunk-size sweep: M=2000, high-noise, max threads (Section 8.1)
log "=== Cache-aligned-dynamic chunk-size sweep (M=2000, sigma=0.20, threads=$N_CORES) ==="
for CHUNK in "${CHUNK_VALUES[@]}"; do
    for REP in $(seq 1 "$N_REPS"); do
        ./enso_cache_aligned_dynamic 2000 0.20 "$REP" "$N_CORES" "$CHUNK" 2>&1 \
            | grep "^HARNESS_CSV" \
            | sed "s/^HARNESS_CSV/cache_dynamic_chunk${CHUNK}/" \
            >> "$OUTFILE"
    done
    log "  Chunk sweep chunk=$CHUNK: $N_REPS reps done"
done
log "Cache-aligned-dynamic complete."

# ---------------------------------------------------------------------------
# SECTION 4: NUMA-aware striping
# ---------------------------------------------------------------------------
log "=== NUMA-aware striping ==="
for M in "${M_VALUES[@]}"; do
    for SIGMA in "${SIGMA_VALUES[@]}"; do
        for THREADS in "${THREAD_COUNTS[@]}"; do
            for REP in $(seq 1 "$N_REPS"); do
                ./enso_numa_striping "$M" "$SIGMA" "$REP" "$THREADS" 2>&1 \
                    | grep "^HARNESS_CSV" \
                    | sed 's/^HARNESS_CSV/numa_striping/' \
                    >> "$OUTFILE"
            done
            log "  NUMA-striping M=$M sigma=$SIGMA threads=$THREADS: $N_REPS reps done"
        done
    done
done
log "NUMA-striping complete."

# ---------------------------------------------------------------------------
# SECTION 5: Probability convergence sweep
# FIX 4: Removed the spurious second CSV header that was injected here.
#         The convergence rows use the same columns as the main data; the
#         extra "convergence_kernel,M,sigma,..." echo caused analyze_results.py
#         to either re-parse the header as a data row or lose the column
#         mapping for all rows that followed it.
# ---------------------------------------------------------------------------
log "=== Probability convergence sweep ==="
for M in 100 500 1000 2000 5000 10000 20000; do
    for SEED in $(seq 1 10); do
        run_sequential "$M" 0.20 "$SEED" | sed 's/^sequential/convergence/' >> "$OUTFILE"
    done
    log "  Convergence M=$M: 10 seeds done"
done
log "Convergence sweep complete."

# ---------------------------------------------------------------------------
# SECTION 6: perf stat cache-miss profiling (if available)
# ---------------------------------------------------------------------------
if [[ "$HAVE_PERF" -eq 1 ]]; then
    log "=== perf stat cache-miss profiling ==="
    {
        echo "============================================================"
        echo " Cache-miss profiling via perf stat"
        echo " M=10000, sigma=0.20, seed=42, threads=$N_CORES"
        echo "============================================================"

        for KERNEL_CMD in \
            "naive_static:./enso_naive_static 10000 0.20 42 $N_CORES" \
            "cache_dynamic:./enso_cache_aligned_dynamic 10000 0.20 42 $N_CORES 8" \
            "numa_striping:./enso_numa_striping 10000 0.20 42 $N_CORES"
        do
            KNAME="${KERNEL_CMD%%:*}"
            KCMD="${KERNEL_CMD#*:}"
            echo ""
            echo "--- $KNAME ---"
            perf stat -e cache-references,cache-misses,L1-dcache-load-misses \
                $KCMD 2>&1 | grep -E "cache-references|cache-misses|L1-dcache|miss rate|#"
        done
    } | tee "$PERF_OUTFILE"
    log "perf results written to $PERF_OUTFILE"
else
    log "Skipping perf stat (not available or permission denied)."
    log "To enable: sudo sysctl kernel.perf_event_paranoid=1"
    {
        echo "perf stat: not run (perf not available or perf_event_paranoid > 1)"
        echo "To get cache-miss data:"
        echo "  sudo sysctl kernel.perf_event_paranoid=1"
        echo "  perf stat -e cache-references,cache-misses \\"
        echo "      ./enso_naive_static 10000 0.20 42 $N_CORES"
        echo "  perf stat -e cache-references,cache-misses \\"
        echo "      ./enso_cache_aligned_dynamic 10000 0.20 42 $N_CORES 8"
    } > "$PERF_OUTFILE"
fi

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
TOTAL_ROWS=$(grep -c "," "$OUTFILE" 2>/dev/null || echo "?")
log "============================================================"
log " All experiments complete."
log " Results file : $OUTFILE  ($TOTAL_ROWS rows)"
log " perf file    : $PERF_OUTFILE"
log "============================================================"
log ""
log " Next step: run the analysis script"
log "   python3 analyze_results.py $OUTFILE"