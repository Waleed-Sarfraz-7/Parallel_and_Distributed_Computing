#!/usr/bin/env python3
"""
analyze_results.py

Reads results.csv produced by run_experiments.sh and prints all the
tables and numbers needed for the PDC project report:

  1. Sequential timing baseline (mean over 20 reps)
  2. Speedup table: S = T_sequential / T_parallel, for each (M, sigma, threads)
  3. Load-imbalance comparison: naive-static vs cache-aligned-dynamic
  4. NUMA negative-result check: NUMA-striping vs cache-aligned-dynamic
  5. Probability convergence table (M* identification)
  6. Chunk-size sweep summary

Usage:
    python3 analyze_results.py results.csv
"""

import sys
import csv
import statistics
from collections import defaultdict

# ---------------------------------------------------------------------------
# Load CSV
# ---------------------------------------------------------------------------
def load(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = None
        for line in reader:
            if not line or line[0].startswith("#"):
                continue
            if header is None:
                header = [c.strip() for c in line]
                continue
            if len(line) < len(header):
                continue
            row = dict(zip(header, [c.strip() for c in line]))
            rows.append(row)
    return rows

def flt(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None

def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None

def stdev(vals):
    vals = [v for v in vals if v is not None]
    return statistics.stdev(vals) if len(vals) > 1 else 0.0

def fmt(v, decimals=4):
    if v is None:
        return "N/A"
    return f"{v:.{decimals}f}"

# ---------------------------------------------------------------------------
# Section 1: Sequential baseline
# ---------------------------------------------------------------------------
def sequential_summary(rows):
    print("\n" + "="*70)
    print(" 1. SEQUENTIAL BASELINE  (mean ± stdev over all reps)")
    print("="*70)
    print(f"{'M':>8}  {'sigma':>6}  {'P(ElNino)':>10}  {'T_total (s)':>12}  "
          f"{'Integrate %':>12}  {'n_reps':>6}")
    print("-"*70)

    groups = defaultdict(list)
    for r in rows:
        if r["kernel"] != "sequential":
            continue
        key = (int(r["M"]), float(r["sigma"]))
        groups[key].append(r)

    for key in sorted(groups):
        M, sigma = key
        g = groups[key]
        t_tots = [flt(r["t_total"]) for r in g]
        t_ints = [flt(r["t_integrate"]) for r in g]
        ps = [flt(r["p_el_nino"]) for r in g]
        t_mean = mean(t_tots)
        t_int_mean = mean(t_ints)
        int_pct = (t_int_mean / t_mean * 100) if t_mean and t_int_mean else None
        print(f"{M:>8}  {sigma:>6.2f}  {fmt(mean(ps)):>10}  "
              f"{fmt(t_mean, 6):>12}  {fmt(int_pct, 1):>11}%  {len(g):>6}")

    return groups

# ---------------------------------------------------------------------------
# Section 2: Speedup table
# ---------------------------------------------------------------------------
def speedup_table(rows, seq_groups):
    print("\n" + "="*70)
    print(" 2. SPEEDUP TABLE  S = T_sequential_mean / T_parallel_mean")
    print("    (Integrate phase wall-clock time)")
    print("="*70)

    # Mean sequential T_integrate per (M, sigma)
    seq_t = {}
    for key, g in seq_groups.items():
        vals = [flt(r["t_integrate"]) for r in g]
        seq_t[key] = mean(vals)

    parallel_kernels = ["naive_static", "cache_dynamic_chunk8", "numa_striping"]
    kernel_labels = {
        "naive_static":        "Naive-Static",
        "cache_dynamic_chunk8":"Cache-Aligned-Dyn",
        "numa_striping":       "NUMA-Striping",
    }

    groups = defaultdict(list)
    for r in rows:
        if r["kernel"] not in parallel_kernels:
            continue
        key = (r["kernel"], int(r["M"]), float(r["sigma"]), int(r["threads"]))
        groups[key].append(r)

    for sigma in [0.10, 0.20]:
        sigma_label = "Low-noise (σ=0.10)" if sigma == 0.10 else "High-noise (σ=0.20)"
        print(f"\n  {sigma_label}")
        print(f"  {'M':>7}  {'Kernel':>20}  {'Threads':>7}  "
              f"{'T_integrate(s)':>15}  {'Speedup S':>10}")
        print(f"  {'-'*65}")
        for M in [500, 2000, 10000]:
            base = seq_t.get((M, sigma))
            for kernel in parallel_kernels:
                label = kernel_labels[kernel]
                for threads in sorted({k[3] for k in groups if k[0] == kernel}):
                    key = (kernel, M, sigma, threads)
                    if key not in groups:
                        continue
                    t_ints = [flt(r["t_integrate"]) for r in groups[key]]
                    t_mean = mean(t_ints)
                    speedup = (base / t_mean) if (base and t_mean) else None
                    print(f"  {M:>7}  {label:>20}  {threads:>7}  "
                          f"{fmt(t_mean, 6):>15}  {fmt(speedup, 3):>10}")

# ---------------------------------------------------------------------------
# Section 3: Load-imbalance comparison
# ---------------------------------------------------------------------------
def imbalance_comparison(rows):
    print("\n" + "="*70)
    print(" 3. LOAD-IMBALANCE FRACTION  I = (max_thread - min_thread) / T_integrate")
    print("    Naive-static vs Cache-aligned-dynamic")
    print("="*70)
    print(f"  {'M':>7}  {'sigma':>6}  {'Threads':>7}  "
          f"{'Naive-Static I':>16}  {'Cache-Dyn I':>12}  {'Reduction':>10}")
    print(f"  {'-'*65}")

    groups = defaultdict(list)
    for r in rows:
        if r["kernel"] not in ("naive_static", "cache_dynamic_chunk8"):
            continue
        key = (r["kernel"], int(r["M"]), float(r["sigma"]), int(r["threads"]))
        groups[key].append(r)

    for M in [500, 2000, 10000]:
        for sigma in [0.10, 0.20]:
            thread_vals = sorted({k[3] for k in groups if k[1] == M and k[2] == sigma})
            for threads in thread_vals:
                ns_key = ("naive_static", M, sigma, threads)
                cd_key = ("cache_dynamic_chunk8", M, sigma, threads)
                ns_vals = [flt(r["imbalance_fraction"]) for r in groups.get(ns_key, [])]
                cd_vals = [flt(r["imbalance_fraction"]) for r in groups.get(cd_key, [])]
                ns_mean = mean(ns_vals)
                cd_mean = mean(cd_vals)
                if ns_mean and cd_mean and ns_mean > 0:
                    reduction_pct = (ns_mean - cd_mean) / ns_mean * 100
                    reduction_str = f"{reduction_pct:+.1f}%"
                else:
                    reduction_str = "N/A"
                print(f"  {M:>7}  {sigma:>6.2f}  {threads:>7}  "
                      f"{fmt(ns_mean):>16}  {fmt(cd_mean):>12}  {reduction_str:>10}")

# ---------------------------------------------------------------------------
# Section 4: NUMA negative result
# ---------------------------------------------------------------------------
def numa_check(rows):
    print("\n" + "="*70)
    print(" 4. NUMA NEGATIVE-RESULT CHECK")
    print("    NUMA-striping vs Cache-aligned-dynamic T_total (should be <3% diff)")
    print("="*70)
    print(f"  {'M':>7}  {'sigma':>6}  {'Threads':>7}  "
          f"{'Cache-Dyn T(s)':>15}  {'NUMA T(s)':>11}  {'Diff %':>8}")
    print(f"  {'-'*60}")

    groups = defaultdict(list)
    for r in rows:
        if r["kernel"] not in ("cache_dynamic_chunk8", "numa_striping"):
            continue
        key = (r["kernel"], int(r["M"]), float(r["sigma"]), int(r["threads"]))
        groups[key].append(r)

    for M in [500, 2000, 10000]:
        for sigma in [0.10, 0.20]:
            thread_vals = sorted({k[3] for k in groups if k[1] == M and k[2] == sigma})
            for threads in thread_vals:
                cd_key = ("cache_dynamic_chunk8", M, sigma, threads)
                nu_key = ("numa_striping", M, sigma, threads)
                cd_vals = [flt(r["t_total"]) for r in groups.get(cd_key, [])]
                nu_vals = [flt(r["t_total"]) for r in groups.get(nu_key, [])]
                cd_mean = mean(cd_vals)
                nu_mean = mean(nu_vals)
                if cd_mean and nu_mean:
                    diff_pct = (nu_mean - cd_mean) / cd_mean * 100
                    flag = " <-- NOT NEGATIVE" if abs(diff_pct) > 3 else ""
                    diff_str = f"{diff_pct:+.2f}%{flag}"
                else:
                    diff_str = "N/A"
                print(f"  {M:>7}  {sigma:>6.2f}  {threads:>7}  "
                      f"{fmt(cd_mean, 6):>15}  {fmt(nu_mean, 6):>11}  {diff_str:>8}")

# ---------------------------------------------------------------------------
# Section 5: Probability convergence / M* identification
# ---------------------------------------------------------------------------
def convergence_table(rows):
    print("\n" + "="*70)
    print(" 5. PROBABILITY CONVERGENCE  P(El Nino) vs M (high-noise, sigma=0.20)")
    print("    Reference: P stabilises within 1% of M=20000 estimate")
    print("="*70)
    print(f"  {'M':>8}  {'Mean P':>10}  {'Stdev P':>10}  {'N seeds':>8}  {'Stable?':>8}")
    print(f"  {'-'*50}")

    groups = defaultdict(list)
    for r in rows:
        if r["kernel"] != "convergence":
            continue
        groups[int(r["M"])].append(flt(r["p_el_nino"]))

    if not groups:
        print("  (No convergence data found -- convergence sweep may not have run)")
        return

    # Reference = largest M available
    ref_M = max(groups.keys())
    ref_p = mean(groups[ref_M])

    for M in sorted(groups.keys()):
        vals = groups[M]
        m = mean(vals)
        s = stdev(vals)
        if ref_p and m is not None:
            within = abs(m - ref_p) < 0.01
            stable = "YES" if within else "no"
        else:
            stable = "?"
        print(f"  {M:>8}  {fmt(m):>10}  {fmt(s):>10}  {len(vals):>8}  {stable:>8}")

    if ref_p is not None:
        print(f"\n  Reference P (M={ref_M}) = {fmt(ref_p)}")

# ---------------------------------------------------------------------------
# Section 6: Chunk-size sweep
# ---------------------------------------------------------------------------
def chunk_sweep(rows):
    print("\n" + "="*70)
    print(" 6. CHUNK-SIZE SWEEP  (M=2000, sigma=0.20, max threads)")
    print("    cache-aligned-dynamic: chunk=1 vs 8 vs 32")
    print("="*70)
    print(f"  {'Chunk':>7}  {'T_integrate(s)':>16}  {'Stdev':>8}  "
          f"{'Imbalance I':>12}  {'Speedup vs chunk=8':>20}")
    print(f"  {'-'*68}")

    groups = defaultdict(list)
    for r in rows:
        if not r["kernel"].startswith("cache_dynamic_chunk"):
            continue
        # Only the M=2000 sigma=0.20 sweep rows
        if int(r["M"]) != 2000 or float(r["sigma"]) != 0.20:
            continue
        chunk = r["kernel"].replace("cache_dynamic_chunk", "")
        groups[int(chunk)].append(r)

    ref_t = None
    if 8 in groups:
        ref_t = mean([flt(r["t_integrate"]) for r in groups[8]])

    for chunk in sorted(groups.keys()):
        g = groups[chunk]
        t_ints = [flt(r["t_integrate"]) for r in g]
        imb = [flt(r["imbalance_fraction"]) for r in g]
        t_mean = mean(t_ints)
        t_std = stdev(t_ints)
        imb_mean = mean(imb)
        if ref_t and t_mean:
            speedup_vs_ref = ref_t / t_mean
            sv = f"{speedup_vs_ref:.3f}x"
        else:
            sv = "N/A"
        print(f"  {chunk:>7}  {fmt(t_mean, 6):>16}  {fmt(t_std, 6):>8}  "
              f"{fmt(imb_mean):>12}  {sv:>20}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python3 analyze_results.py results.csv")
        sys.exit(1)

    path = sys.argv[1]
    print(f"Loading {path} ...")
    rows = load(path)
    print(f"Loaded {len(rows)} rows.")

    kernels_found = sorted({r["kernel"] for r in rows})
    print(f"Kernels found: {kernels_found}")

    seq_groups = sequential_summary(rows)
    speedup_table(rows, seq_groups)
    imbalance_comparison(rows)
    numa_check(rows)
    convergence_table(rows)
    chunk_sweep(rows)

    print("\n" + "="*70)
    print(" Done. Copy the tables above into your report.")
    print(" Tip: redirect to a file:  python3 analyze_results.py results.csv > report_tables.txt")
    print("="*70)

if __name__ == "__main__":
    main()
