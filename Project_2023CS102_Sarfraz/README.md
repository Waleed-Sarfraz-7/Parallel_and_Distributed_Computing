# ENSO Parallel Ensemble Simulator

## Project Overview

This project implements a Monte Carlo ensemble simulator for the **stochastic Delayed Oscillator model of ENSO** (El Niño Southern Oscillation) proposed by Battisti & Hirst (1989). The core model is parallelized across multiple computing paradigms to compare performance and load-balancing characteristics.

**Author:** Waleed Sarfraz (2023-CS-102) | UET Lahore  
**Course:** Parallel and Distributed Computing  
**Year:** 2023

### Mathematical Model

The simulator solves the stochastic delay differential equation:

$$\frac{dT}{dt} = aT(t) - bT(t - \tau) + \sigma\xi(t)$$

Where:
- $T(t)$ : Sea Surface Temperature (SST) anomaly
- $a, b$ : Model parameters (coupling and damping)
- $\tau$ : Delay term (ENSO memory)
- $\sigma$ : Noise amplitude (wind-burst forcing)
- $\xi(t)$ : Gaussian white noise

**Numerical Integration:** Euler-Maruyama scheme (Higham, 2001)

---

## Project Structure

```
Project_2023CS102_Sarfraz/
├── README.md                          # This file
├── data/                              # Input data (if any)
├── docs/
│   └── figures/                       # Project figures and documentation
├── results/
│   └── raw_outputs/                   # Compiled binaries and experimental results
│       ├── enso_sequential            # Sequential baseline
│       ├── enso_naive_static          # OpenMP (naive-static)
│       ├── enso_cache_aligned_dynamic # OpenMP (cache-aligned-dynamic)
│       ├── enso_numa_striping         # OpenMP (NUMA-aware striping)
│       ├── enso_pthreads              # Pthreads implementation
│       ├── enso_mpi                   # MPI implementation
│       ├── results.csv                # Experimental results in CSV format
│       └── perf_results.txt           # Performance statistics (if perf available)
├── scripts/
│   ├── run_experiments.sh             # Main experiment harness (benchmarking automation)
│   ├── analyze_results.py             # Python script for result analysis
│   └── generate_figures.py            # Generate visualization figures
└── src/
    ├── sequential/
    │   └── main_seq.c                 # Sequential baseline (single-thread)
    ├── openmp/
    │   ├── enso_naive_static.c        # Naive static scheduling (false sharing)
    │   ├── enso_cache_aligned_dynamic.c  # Cache-aligned dynamic scheduling
    │   └── enso_numa_striping.c       # NUMA-aware striping
    ├── pthreads/
    │   └── main_pth.c                 # POSIX Threads implementation
    └── mpi/
        └── main_mpi.c                 # Message Passing Interface (MPI)
```

---

## System Requirements

### Required Tools

- **GCC compiler** (version 9.0 or later)
- **OpenMP** (built-in with GCC; enable with `-fopenmp`)
- **POSIX Threads library** (`-pthread` flag, standard on Linux)
- **OpenMPI** or **MPICH** (for MPI variant)
- **Math library** (`-lm` linker flag)

### Optional Tools

- **perf** (Linux performance analysis tool for cache-miss profiling)
- **Python 3** (for result analysis and visualization)
- **GNU Make** (optional, for build automation)

### Tested Platforms

- **OS:** Windows 10 (WSL2 Ubuntu 22.04)
- **Architecture:** x86-64
- **Compiler:** GCC 9.x, 10.x, 11.x

---

## Compilation Commands

Each variant compiles to a separate executable. All binaries are placed in `results/raw_outputs/`.

### 1. Sequential Baseline

The sequential (single-thread) implementation serves as the reference for correctness and performance comparison.

```bash
cd src/sequential
gcc -O2 -Wall -std=c11 -o ../../results/raw_outputs/enso_sequential main_seq.c -lm
```

**Optimization flags:**
- `-O2` : Optimization level 2 (recommended balance of speed and compile time)
- `-Wall` : Enable all common warnings
- `-std=c11` : C11 standard
- `-lm` : Link mathematics library (for `sqrt()`, `exp()`, etc.)

### 2. OpenMP: Naive-Static (Baseline Parallel)

Direct OpenMP parallelization with default static scheduling. This implementation exposes false sharing between cache lines to establish the baseline parallel overhead.

```bash
cd src/openmp
gcc -O2 -fopenmp -Wall -std=c11 -o ../../results/raw_outputs/enso_naive_static enso_naive_static.c -lm
```

**Optimization flags:**
- `-fopenmp` : Enable OpenMP parallelization
- All other flags as above

### 3. OpenMP: Cache-Aligned Dynamic Scheduling

Optimized OpenMP variant with cache-line alignment and dynamic scheduling to reduce false sharing.

```bash
cd src/openmp
gcc -O2 -fopenmp -Wall -std=c11 -o ../../results/raw_outputs/enso_cache_aligned_dynamic enso_cache_aligned_dynamic.c -lm
```

### 4. OpenMP: NUMA-Striping

NUMA-aware (Non-Uniform Memory Access) striping strategy for systems with multiple memory banks.

```bash
cd src/openmp
gcc -O2 -fopenmp -Wall -std=c11 -o ../../results/raw_outputs/enso_numa_striping enso_numa_striping.c -lm
```

### 5. POSIX Threads (Pthreads)

Traditional thread-pool implementation using POSIX Threads with data decomposition.

```bash
cd src/pthreads
gcc -O2 -pthread -Wall -std=c11 -o ../../results/raw_outputs/enso_pthreads main_pth.c -lm
```

**Optimization flags:**
- `-pthread` : Enable POSIX Threads support

### 6. Message Passing Interface (MPI)

Distributed-memory parallelization using MPI. Ranks distribute ensemble members and perform local integration.

```bash
cd src/mpi
mpicc -O2 -Wall -std=c11 -o ../../results/raw_outputs/enso_mpi main_mpi.c -lm
```

**Note:** If `mpicc` is not on your PATH:
```bash
gcc -O2 -Wall -std=c11 \
    -I/usr/lib/x86_64-linux-gnu/openmpi/include \
    -L/usr/lib/x86_64-linux-gnu/openmpi/lib \
    -o ../../results/raw_outputs/enso_mpi main_mpi.c -lmpi -lm
```

### Compile All Variants (One-Liner)

```bash
#!/bin/bash
cd src

# Sequential
gcc -O2 -Wall -std=c11 -o ../results/raw_outputs/enso_sequential sequential/main_seq.c -lm

# OpenMP variants
gcc -O2 -fopenmp -Wall -std=c11 -o ../results/raw_outputs/enso_naive_static openmp/enso_naive_static.c -lm
gcc -O2 -fopenmp -Wall -std=c11 -o ../results/raw_outputs/enso_cache_aligned_dynamic openmp/enso_cache_aligned_dynamic.c -lm
gcc -O2 -fopenmp -Wall -std=c11 -o ../results/raw_outputs/enso_numa_striping openmp/enso_numa_striping.c -lm

# Pthreads
gcc -O2 -pthread -Wall -std=c11 -o ../results/raw_outputs/enso_pthreads pthreads/main_pth.c -lm

# MPI
mpicc -O2 -Wall -std=c11 -o ../results/raw_outputs/enso_mpi mpi/main_mpi.c -lm

echo "All binaries compiled to ../results/raw_outputs/"
```

---

## Running the Executables

### 1. Sequential Baseline

```bash
cd results/raw_outputs
./enso_sequential [M] [sigma] [seed]
```

**Parameters:**
- `M` : Ensemble size (default: 10,000 members)
- `sigma` : Wind-burst noise amplitude (default: 0.20)
- `seed` : PRNG master seed (default: 42)

**Example runs:**
```bash
# Run with default parameters
./enso_sequential

# Run with M=500, sigma=0.10, seed=42
./enso_sequential 500 0.10 42

# Run with M=2000
./enso_sequential 2000
```

**Output:**
```
Ensemble size (M):        10000
Sigma (noise amplitude):  0.20
Master seed:              42
---
Init time:     0.0015 s
Integrate time: 8.3421 s
Detect time:   0.0012 s
Aggregate time: 0.0001 s
Total time:    8.3449 s
---
El Nino count:   1234
P(El Nino):      0.1234 (12.34%)
```

### 2. OpenMP: Naive-Static

```bash
cd results/raw_outputs
./enso_naive_static [M] [sigma] [seed]
```

**Parameters:** Same as sequential

**Thread count control:**
```bash
# Run with 4 threads
OMP_NUM_THREADS=4 ./enso_naive_static 10000 0.20 42

# Run with all available cores
./enso_naive_static 10000 0.20 42
```

### 3. OpenMP: Cache-Aligned Dynamic

```bash
cd results/raw_outputs
OMP_NUM_THREADS=4 ./enso_cache_aligned_dynamic 10000 0.20 42
```

**Parameters:** Same as sequential + OpenMP thread count via `OMP_NUM_THREADS`

### 4. OpenMP: NUMA-Striping

```bash
cd results/raw_outputs
OMP_NUM_THREADS=4 ./enso_numa_striping 10000 0.20 42
```

**Parameters:** Same as sequential + OpenMP thread count

### 5. POSIX Threads (Pthreads)

```bash
cd results/raw_outputs
./enso_pthreads [M] [sigma] [seed] [num_threads]
```

**Parameters:**
- `M` : Ensemble size (default: 10,000)
- `sigma` : Noise amplitude (default: 0.20)
- `seed` : PRNG master seed (default: 42)
- `num_threads` : Number of worker threads (default: 4)

**Example runs:**
```bash
# Default (4 threads)
./enso_pthreads

# 2 threads
./enso_pthreads 10000 0.20 42 2
```

### 6. Message Passing Interface (MPI)

```bash
cd results/raw_outputs
mpirun -np <num_processes> ./enso_mpi [M] [sigma] [seed]
```

**Parameters:**
- `-np <num_processes>` : Number of MPI processes
- `M` : Total ensemble size (distributed across processes)
- `sigma` : Noise amplitude
- `seed` : PRNG master seed

**Example runs:**
```bash
# Run with 4 MPI processes
mpirun -np 4 ./enso_mpi 10000 0.20 42

# Using OpenMPI with per-host process binding
mpirun -np 4 --map-by node ./enso_mpi 10000 0.20 42
```

**Output (from MPI process 0 only):**
```
MPI ensemble simulator initialized.
Processes: 4, Members per process: 2500
...
[Output from all processes shows timing and results]
```

---

## Automated Experiment Harness

The project includes a comprehensive bash script (`run_experiments.sh`) that automates compilation, execution, and result collection across all parallel configurations.

### Quick Start

```bash
cd scripts
chmod +x run_experiments.sh
./run_experiments.sh
```

### Full Workflow with Custom Parameters

```bash
# Override number of cores and repetitions
cd scripts
N_CORES=4 N_REPS=30 ./run_experiments.sh
```

### What the Script Does

1. **Compilation:**
   - Compiles all 6 binaries (sequential + 3 OpenMP + 1 Pthreads + 1 MPI)
   - Places all executables in `results/raw_outputs/`

2. **Experiment Matrix:**
   - **Ensemble sizes:** M ∈ {500, 2,000, 10,000}
   - **Noise levels:** σ ∈ {0.10, 0.20}
   - **Thread counts:** 1, 2, and max available (N_CORES)
   - **Chunk sizes (dynamic):** {1, 8, 32} for cache-aligned dynamic
   - **Repetitions:** N_REPS=20 (default)

3. **Output:**
   - **CSV file:** `results/raw_outputs/results.csv`
   - **Performance stats:** `results/raw_outputs/perf_results.txt` (if perf available)

### CSV Output Format

Each row in `results.csv` contains:
```
kernel, M, sigma, seed, threads, p_el_nino, el_nino_count,
t_init, t_integrate, t_detect, t_aggregate, t_total,
thread_min, thread_max, imbalance_fraction
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `N_CORES` | Auto-detected | Number of CPU cores to use |
| `N_REPS` | 20 | Repetitions per experiment configuration |
| `OMP_NUM_THREADS` | N_CORES | OpenMP thread count |
| `OMP_SCHEDULE` | static | OpenMP scheduling strategy |

### Optional: Performance Profiling with perf

If `perf` is available and properly configured:

```bash
# Enable perf (one-time setup)
sudo sysctl kernel.perf_event_paranoid=1

# Run experiments with perf cache-miss profiling
./run_experiments.sh
```

The script will automatically detect `perf` and collect cache statistics.

---

## Result Analysis

### Analyzing the CSV Results

```bash
cd scripts
python3 analyze_results.py
```

This script:
- Loads `results/raw_outputs/results.csv`
- Computes summary statistics (mean, std, min, max times)
- Compares parallel variants against sequential baseline
- Reports speedup and efficiency metrics

### Generating Figures

```bash
python3 generate_figures.py
```

This generates:
- **Speedup plots** (time vs. thread count)
- **Load-imbalance heatmaps** (showing false-sharing effects)
- **Probability distributions** (P(El Niño) comparisons)
- **Cache-miss profiles** (if perf data available)

---

## Correctness Verification

All parallel implementations must reproduce the sequential baseline's probability estimate to within **1% statistical tolerance** at the same (M, sigma, seed).

### Verification Script

```bash
#!/bin/bash
cd results/raw_outputs

# Run sequential baseline
SEQ_PROB=$(./enso_sequential 10000 0.20 42 | grep "P(El Nino)" | awk '{print $2}')

# Run OpenMP variants with 4 threads
OMP_PROB=$(OMP_NUM_THREADS=4 ./enso_naive_static 10000 0.20 42 | grep "P(El Nino)" | awk '{print $2}')

# Run Pthreads with 4 threads
PTH_PROB=$(./enso_pthreads 10000 0.20 42 4 | grep "P(El Nino)" | awk '{print $2}')

# Run MPI with 4 processes
MPI_PROB=$(mpirun -np 4 ./enso_mpi 10000 0.20 42 | grep "P(El Nino)" | awk '{print $2}')

echo "Sequential P(El Nino):     $SEQ_PROB"
echo "OpenMP P(El Nino):         $OMP_PROB"
echo "Pthreads P(El Nino):       $PTH_PROB"
echo "MPI P(El Nino):            $MPI_PROB"
```

---

## Key Implementation Details

### Shared Features (All Variants)

- **PRNG:** SplitMix64 (deterministic seeding ensures reproducibility)
- **Delay representation:** Fixed-size history ring buffer
- **Integration time:** T_max = 3600 time steps
- **Threshold detection:** P(T_peak > 0.5°C) defines El Niño probability

### Sequential Baseline (`main_seq.c`)

- Single-threaded reference implementation
- Establishes baseline timing and probability
- No parallelization overhead

### OpenMP Variants

| Variant | Strategy | False Sharing | Cache Alignment |
|---------|----------|---------------|-----------------|
| **Naive-Static** | Static scheduling, unpadded buffers | **High** (intentional) | None |
| **Cache-Aligned** | Dynamic scheduling, padded buffers | Reduced | Yes (64 bytes) |
| **NUMA-Striping** | Memory-aware stripe distribution | Minimized | NUMA-aware |

### Pthreads (`main_pth.c`)

- Manual thread pool with data decomposition
- Mutex-protected result aggregation
- Explicit thread synchronization with barriers

### MPI (`main_mpi.c`)

- Distributed memory parallelization
- Rank 0 (master) distributes work
- Local integration on each rank (no communication during solve)
- `MPI_Reduce()` for final aggregation

---

## Troubleshooting

### Common Issues

#### 1. `gcc: command not found`

**Solution:** Install GCC
```bash
sudo apt-get install build-essential
```

#### 2. `-fopenmp` not recognized

**Solution:** Install OpenMP support
```bash
sudo apt-get install libomp-dev
```

#### 3. `mpicc` not found

**Solution:** Install OpenMPI
```bash
sudo apt-get install openmpi-bin libopenmpi-dev
```

Or check MPI path:
```bash
which mpicc
locate mpicc
find /usr -name mpicc 2>/dev/null
```

#### 4. Linking errors with `-lm`

**Solution:** Ensure math library is installed
```bash
sudo apt-get install libc6-dev
```

#### 5. MPI runs but hangs or crashes

**Solution:** Check MPI installation and host file
```bash
mpirun -np 2 echo "MPI test"
mpirun -np 2 hostname
```

#### 6. Performance results show zero speedup

**Possible causes:**
- System load interference
- Too few ensemble members (increase M)
- Scheduler contention
- **Solution:** Run experiments during quiet period; increase M; use process pinning

---

## Project Documentation

- **Main document:** See `docs/figures/PDC_Final_Project.pdf` for detailed methodology, results, and analysis
- **Code comments:** Each `.c` file contains extensive documentation of algorithms and parallelization strategies

---

## References

1. Battisti, D. S., & Hirst, A. C. (1989). *Interannual variability in a tropical atmosphere–ocean model: Influence of the basic state, ocean geometry, and nonlinearity.* Journal of the Atmospheric Sciences, 46(12), 1687–1712.

2. Higham, D. J. (2001). *An algorithmic introduction to numerical simulation of stochastic differential equations.* SIAM Review, 43(3), 525–546.

3. Ghil, M., Zaliapin, I., & Thompson, S. (2008). *A delay differential model of ENSO variability: Parametric instability and the distribution of extremes.* Nonlinear Processes in Geophysics, 15(6), 955–968.

4. Chen et al. (2023). *Stochastic ENSO dynamics in a simplified coupled ocean–atmosphere model.* Journal of Advances in Modeling Earth Systems (JAMES).

---

## License

This project is part of the Parallel and Distributed Computing course at UET Lahore.

---

## Contact & Author

**Waleed Sarfraz**  
Student ID: 2023-CS-102  
UET Lahore | Pakistan  
Parallel and Distributed Computing Project | 2023
