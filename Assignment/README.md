# Parallel Assignment: Floyd-Warshall All-Pairs Shortest Path

## Student Information
- Name: Waleed Sarfraz
- Roll Number: 2023-CS-102
- Course: Parallel and Distributed Computing
- Instructor: Waqas Ali

## Problem Description
Floyd-Warshall computes the shortest path between every pair of vertices in a
weighted directed graph. Originally solved in a Data Structures / Algorithms
course, it has O(N³) complexity and is well-suited for row-striped MPI
parallelisation.

## How to Run

### Build everything
```bash
make all
```

### Sequential Version
```bash
./sequential/sequential -n 1000
```

### Parallel Version
```bash
mpirun -np 4 ./parallel/parallel -n 1000
```

### Verify Correctness
```bash
./sequential/sequential -n 200          # step 1: generate reference
mpirun -np 4 ./parallel/parallel -n 200 # step 2: auto-verified
```

## Results Summary
- Best speedup achieved: [X]× with [Y] processes
- Efficiency at highest process count: [Z]%

## Repository Structure
```
├── sequential/   – original O(N³) sequential implementation
├── parallel/     – MPI row-striped parallel implementation
├── results/      – timing_data.csv, speedup_plot.png, scaling_plot.png
├── report/       – report.pdf
└── Makefile
```
