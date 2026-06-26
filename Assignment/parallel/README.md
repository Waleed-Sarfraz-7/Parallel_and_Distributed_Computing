# Parallel Floyd-Warshall (MPI Collectives)

## Parallelisation Approach

**Row-striped distribution with MPI Broadcast + Gather**

The N×N distance matrix is divided into horizontal strips — each process owns
approximately N/P rows. For each intermediate vertex k:

1. The process that owns row k **broadcasts** that row to all others (`MPI_Bcast`).
2. Every process independently relaxes its own rows using the broadcast row.
3. After all k iterations, root **gathers** all rows (`MPI_Gatherv`).

This is a classic *iterative with global sync* pattern.

## Data Distribution Strategy

| Rank | Rows owned          |
|------|---------------------|
| 0    | 0 … N/P-1           |
| 1    | N/P … 2N/P-1        |
| …    | …                   |
| P-1  | (P-1)N/P … N-1      |

Remainder rows (when N is not divisible by P) go to the last rank.

## Communication Pattern

| Operation     | When          | Cost             |
|---------------|---------------|------------------|
| `MPI_Scatterv`| Once at start | O(N²)            |
| `MPI_Bcast`   | Every k step  | O(N log P) × N   |
| `MPI_Gatherv` | Once at end   | O(N²)            |

## Compilation

```bash
mpicc -O2 -o parallel/parallel parallel/parallel.c -lm
```

## Usage

```bash
# 4 processes, 1000 vertices
mpirun -np 4 ./parallel/parallel -n 1000

# 8 processes, 2000 vertices
mpirun -np 8 ./parallel/parallel -n 2000

# From file
mpirun -np 4 ./parallel/parallel -n 5 -i graph.txt
```

## Correctness Verification

Run the sequential version first (same -n), then the parallel version.
The parallel code will load `seq_result.bin` and compare results automatically.

```bash
./sequential/sequential -n 200      # saves seq_result.bin
mpirun -np 4 ./parallel/parallel -n 200   # compares against seq_result.bin
```

## Example Output

```
=== Parallel Floyd-Warshall (MPI Collectives) ===
Vertices           : 1000
Processes          : 4
Rows per process   : ~250
Execution time     : 1.182 seconds
[Verify] Result matches sequential output. CORRECT.
```
