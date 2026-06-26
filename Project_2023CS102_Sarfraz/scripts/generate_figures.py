#!/usr/bin/env python3
"""
generate_figures.py
Generates the 3 figures needed for the IEEE paper from results.csv.

Usage:
    python3 generate_figures.py results/raw_outputs/results.csv

Output (saved to docs/figures/):
    fig1_speedup.pdf
    fig3_convergence.pdf
    fig4_chunksweep.pdf
"""

import sys
import csv
import os
import statistics
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── helpers ────────────────────────────────────────────────────────────────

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
            rows.append(dict(zip(header, [c.strip() for c in line])))
    return rows

def flt(s):
    try:    return float(s)
    except: return None

def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None

def stdev(vals):
    vals = [v for v in vals if v is not None]
    return statistics.stdev(vals) if len(vals) > 1 else 0.0

# ── IEEE-style plot defaults ────────────────────────────────────────────────

plt.rcParams.update({
    'font.family':      'serif',
    'font.size':        9,
    'axes.titlesize':   9,
    'axes.labelsize':   9,
    'xtick.labelsize':  8,
    'ytick.labelsize':  8,
    'legend.fontsize':  8,
    'lines.linewidth':  1.4,
    'lines.markersize': 5,
    'figure.dpi':       150,
})

COLORS = {
    'naive_static':          '#e41a1c',   # red
    'cache_dynamic_chunk8':  '#377eb8',   # blue
    'numa_striping':         '#4daf4a',   # green
}
LABELS = {
    'naive_static':         'Naive-Static',
    'cache_dynamic_chunk8': 'Cache-Aligned-Dyn',
    'numa_striping':        'NUMA-Striping',
}
MARKERS = {
    'naive_static':         'o',
    'cache_dynamic_chunk8': 's',
    'numa_striping':        '^',
}
LINESTYLES = {
    500:   ':',
    2000:  '--',
    10000: '-',
}

# ═══════════════════════════════════════════════════════════════════════════
# FIG 1 — Speedup vs Threads
# ═══════════════════════════════════════════════════════════════════════════

def fig1_speedup(rows, outdir):
    # sequential mean T_integrate per (M, sigma)
    seq = defaultdict(list)
    for r in rows:
        if r['kernel'] == 'sequential':
            v = flt(r['t_integrate'])
            if v: seq[(int(r['M']), float(r['sigma']))].append(v)
    seq_mean = {k: mean(v) for k, v in seq.items()}

    # parallel data
    par = defaultdict(list)
    kernels = ['naive_static', 'cache_dynamic_chunk8', 'numa_striping']
    for r in rows:
        if r['kernel'] not in kernels:
            continue
        key = (r['kernel'], int(r['M']), float(r['sigma']), int(r['threads']))
        v = flt(r['t_integrate'])
        if v: par[key].append(v)

    sigmas      = [0.10, 0.20]
    sigma_labels = {0.10: r'Low-noise ($\sigma=0.10$)',
                    0.20: r'High-noise ($\sigma=0.20$)'}
    M_vals      = [500, 2000, 10000]
    threads_all = sorted({k[3] for k in par})

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)

    for ax, sigma in zip(axes, sigmas):
        # ideal reference
        ax.plot(threads_all, threads_all, 'k--', lw=0.8,
                label='Ideal linear', zorder=0)

        for kernel in kernels:
            for M in M_vals:
                speedups, ts = [], []
                base = seq_mean.get((M, sigma))
                if not base:
                    continue
                for t in threads_all:
                    vals = par.get((kernel, M, sigma, t), [])
                    m = mean(vals)
                    if m:
                        speedups.append(base / m)
                        ts.append(t)
                if not speedups:
                    continue
                lw_extra = {500: 0.8, 2000: 1.2, 10000: 1.8}[M]
                ax.plot(ts, speedups,
                        color=COLORS[kernel],
                        marker=MARKERS[kernel],
                        linestyle=LINESTYLES[M],
                        linewidth=lw_extra,
                        alpha=0.85,
                        zorder=2)

        ax.set_title(sigma_labels[sigma])
        ax.set_xlabel('Thread count')
        ax.set_xticks(threads_all)
        ax.set_xlim(0.5, max(threads_all) + 0.5)
        ax.set_ylim(0, max(threads_all) + 0.4)
        ax.grid(True, linestyle=':', alpha=0.4)

    axes[0].set_ylabel('Speedup $S$')

    # legend: kernels
    kernel_handles = [
        mpatches.Patch(color=COLORS[k], label=LABELS[k])
        for k in kernels
    ]
    # legend: M line widths
    M_handles = [
        plt.Line2D([0], [0], color='gray', linestyle=LINESTYLES[M],
                   linewidth={500:0.8,2000:1.2,10000:1.8}[M],
                   label=f'$M={M}$')
        for M in M_vals
    ]
    ideal_handle = plt.Line2D([0], [0], color='k', linestyle='--',
                              lw=0.8, label='Ideal linear')
    fig.legend(handles=kernel_handles + M_handles + [ideal_handle],
               loc='lower center', ncol=4,
               bbox_to_anchor=(0.5, -0.18), frameon=True, fontsize=7)

    fig.suptitle('Fig. 1 — Speedup vs Thread Count\n'
                 '(line weight ∝ ensemble size $M$)', fontsize=8)
    fig.tight_layout(rect=[0, 0.10, 1, 0.95])
    path = os.path.join(outdir, 'fig1_speedup.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 3 — Probability Convergence
# ═══════════════════════════════════════════════════════════════════════════

def fig3_convergence(rows, outdir):
    data = defaultdict(list)
    for r in rows:
        if r['kernel'] == 'convergence':
            v = flt(r['p_el_nino'])
            if v is not None:
                data[int(r['M'])].append(v)

    if not data:
        print("  WARNING: no convergence data found — skipping fig3")
        return

    Ms      = sorted(data.keys())
    means   = [mean(data[M]) for M in Ms]
    stdevs  = [stdev(data[M]) for M in Ms]
    ref_p   = means[-1]          # largest M = reference

    fig, ax = plt.subplots(figsize=(3.2, 2.6))

    means_arr  = np.array(means)
    stdevs_arr = np.array(stdevs)

    ax.fill_between(Ms,
                    means_arr - 2*stdevs_arr,
                    means_arr + 2*stdevs_arr,
                    alpha=0.15, color='#377eb8', label=r'$\pm 2\sigma$')
    ax.fill_between(Ms,
                    means_arr - stdevs_arr,
                    means_arr + stdevs_arr,
                    alpha=0.30, color='#377eb8', label=r'$\pm 1\sigma$')
    ax.plot(Ms, means_arr, 'o-', color='#377eb8', lw=1.4,
            markersize=4, label='Mean $P$', zorder=3)

    # 1 % tolerance band around reference
    ax.axhline(ref_p + 0.01, color='gray', lw=0.8, ls=':', label='±1% ref')
    ax.axhline(ref_p - 0.01, color='gray', lw=0.8, ls=':')
    ax.axhline(ref_p, color='k', lw=0.8, ls='--', label=f'Ref $P$ (M={Ms[-1]})')

    ax.set_xscale('log')
    ax.set_xlabel('Ensemble size $M$')
    ax.set_ylabel('$P$(El Niño)')
    ax.set_title(r'Fig. 3 — Convergence ($\sigma=0.20$)', fontsize=8)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, linestyle=':', alpha=0.4)
    fig.tight_layout()

    path = os.path.join(outdir, 'fig3_convergence.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 4 — Chunk-size Sweep
# ═══════════════════════════════════════════════════════════════════════════

def fig4_chunksweep(rows, outdir):
    data = {}
    for r in rows:
        k = r['kernel']
        if not k.startswith('cache_dynamic_chunk'):
            continue
        if int(r['M']) != 2000 or float(r['sigma']) != 0.20:
            continue
        chunk = int(k.replace('cache_dynamic_chunk', ''))
        data.setdefault(chunk, {'t': [], 'imb': []})
        t = flt(r['t_integrate'])
        i = flt(r['imbalance_fraction'])
        if t: data[chunk]['t'].append(t)
        if i: data[chunk]['imb'].append(i)

    if not data:
        print("  WARNING: no chunk-sweep data found — skipping fig4")
        return

    chunks   = sorted(data.keys())
    t_means  = [mean(data[c]['t'])   for c in chunks]
    t_stds   = [stdev(data[c]['t'])  for c in chunks]
    i_means  = [mean(data[c]['imb']) for c in chunks]

    x = np.arange(len(chunks))
    width = 0.45

    fig, ax1 = plt.subplots(figsize=(3.2, 2.6))
    ax2 = ax1.twinx()

    bars = ax1.bar(x, t_means, width, yerr=t_stds, capsize=3,
                   color='#377eb8', alpha=0.8, label='$T_{integrate}$ (s)',
                   error_kw={'elinewidth': 0.8})
    line, = ax2.plot(x, i_means, 'o-', color='#e41a1c', lw=1.4,
                     markersize=5, label='Imbalance $I$')

    ax1.set_xticks(x)
    ax1.set_xticklabels([f'chunk={c}' for c in chunks])
    ax1.set_ylabel('$T_{integrate}$ (s)', color='#377eb8')
    ax1.tick_params(axis='y', labelcolor='#377eb8')
    ax2.set_ylabel('Imbalance fraction $I$', color='#e41a1c')
    ax2.tick_params(axis='y', labelcolor='#e41a1c')
    ax1.set_title('Fig. 4 — Chunk-size Sweep\n'
                  r'($M=2000$, $\sigma=0.20$, 4 threads)', fontsize=8)

    handles = [bars, line]
    labels  = ['$T_{integrate}$ ± 1σ', 'Imbalance $I$']
    ax1.legend(handles, labels, fontsize=7, loc='upper left')
    ax1.grid(True, axis='y', linestyle=':', alpha=0.4)
    fig.tight_layout()

    path = os.path.join(outdir, 'fig4_chunksweep.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")

# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 generate_figures.py <path/to/results.csv>")
        sys.exit(1)

    csv_path = sys.argv[1]
    # output next to the project docs/figures/
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    outdir = os.path.join(project_root, 'docs', 'figures')
    os.makedirs(outdir, exist_ok=True)

    print(f"Loading {csv_path} ...")
    rows = load(csv_path)
    print(f"Loaded {len(rows)} rows.")
    print(f"Saving figures to {outdir}/")

    fig1_speedup(rows, outdir)
    fig3_convergence(rows, outdir)
    fig4_chunksweep(rows, outdir)

    print("\nDone! Now add these lines to paper.tex where the placeholder notes are:")
    print()
    print(r"  Fig 1 (after speedup table):")
    print(r"  \begin{figure}[H]")
    print(r"  \centering")
    print(r"  \includegraphics[width=\columnwidth]{../docs/figures/fig1_speedup.pdf}")
    print(r"  \caption{Speedup $S$ vs thread count for all configurations and")
    print(r"  ensemble sizes. Line weight scales with $M$. Ideal linear reference shown dashed.}")
    print(r"  \label{fig:speedup}")
    print(r"  \end{figure}")
    print()
    print(r"  Fig 3 (after convergence table):")
    print(r"  \begin{figure}[H]")
    print(r"  \centering")
    print(r"  \includegraphics[width=\columnwidth]{../docs/figures/fig3_convergence.pdf}")
    print(r"  \caption{$P$(\text{El Niño}) $\pm1\sigma$ and $\pm2\sigma$ bands vs $M$.}")
    print(r"  \label{fig:convergence}")
    print(r"  \end{figure}")
    print()
    print(r"  Fig 4 (after chunk-sweep table):")
    print(r"  \begin{figure}[H]")
    print(r"  \centering")
    print(r"  \includegraphics[width=\columnwidth]{../docs/figures/fig4_chunksweep.pdf}")
    print(r"  \caption{Chunk-size sweep for Cache-Aligned-Dynamic.}")
    print(r"  \label{fig:chunksweep}")
    print(r"  \end{figure}")

if __name__ == '__main__':
    main()