# Lab 3: Collective Communication in MPI

## Overview
This lab focused on collective communication in MPI — operations that involve all processes in a communicator simultaneously. After learning point-to-point communication in Lab 1, this lab introduced higher-level primitives: `MPI_Bcast`, `MPI_Reduce`, `MPI_Scatter`, `MPI_Gather`, `MPI_Allreduce`, `MPI_Scatterv`, and `MPI_Gatherv`.

The exercises progressively built understanding from simple broadcasting, to parallel array summation with scatter/gather, to a full parallel matrix-vector multiplication. A key theme throughout was comparing the efficiency and clarity of collective operations against equivalent manual point-to-point implementations.

---

## Files

### C Programs

**bcast_example.c**
Demonstrates `MPI_Bcast`. Process 0 initialises an integer value and broadcasts it to all other processes. Shows how to distribute a single shared parameter (such as a problem size or configuration value) without writing individual send calls.

**reduce_sum.c**
Reimplements the parallel sum from Lab 1 using `MPI_Reduce` instead of explicit sends and receives. Each process computes a partial sum of its assigned range, and the root collects the global sum. Includes timing and verification against the analytical result.

**scatter_gather.c**
Demonstrates `MPI_Scatter` and `MPI_Gather` together. Process 0 creates a full array, scatters equal-sized chunks to all processes, each process computes a local sum, and results are gathered back to root. Also demonstrates `MPI_Allreduce` as an alternative to get the total on every process.

**scatterv_gatherv.c**
Generalised version of scatter/gather using `MPI_Scatterv` and `MPI_Gatherv` to handle cases where the array size is not evenly divisible by the number of processes. Uses `sendcounts` and `displs` arrays to specify per-process chunk sizes and offsets.

**matvec.c**
Parallel matrix-vector multiplication implementing `y = A * x`. Rows of the matrix `A` are distributed among processes using `MPI_Scatter`. The vector `x` is replicated on all processes using `MPI_Bcast`. Each process computes its local rows of the result, and the partial result vectors are assembled on root using `MPI_Gather`.

---

## Compilation and Execution

### Compiling
```bash
mpicc -O2 -o bcast_example bcast_example.c
mpicc -O2 -o reduce_sum reduce_sum.c
mpicc -O2 -o scatter_gather scatter_gather.c
mpicc -O2 -o scatterv_gatherv scatterv_gatherv.c
mpicc -O2 -o matvec matvec.c
```

### Running
```bash
mpirun -np 4 ./bcast_example
mpirun -np 4 ./reduce_sum
mpirun -np 4 ./scatter_gather
mpirun -np 4 ./scatterv_gatherv
mpirun -np 4 ./matvec
```

> Experiment with different values of `-np` (1, 2, 4, 8) to observe how performance scales.

---

## Example Output

![Screenshot 1](images/p1.png)
![Screenshot 2](images/p2.png)
![Screenshot 3](images/p3.png)
![Screenshot 4](images/p4.png)


## Collective Operations Summary

| Operation       | Description                                           | Typical Use                              |
|-----------------|-------------------------------------------------------|------------------------------------------|
| `MPI_Bcast`     | Root sends same data to all processes                 | Distributing input parameters            |
| `MPI_Reduce`    | All processes contribute; result goes to root         | Global sums, maxima, dot products        |
| `MPI_Scatter`   | Root splits array and sends one chunk per process     | Distributing data for parallel work      |
| `MPI_Gather`    | Each process sends a chunk; root concatenates them    | Collecting parallel results              |
| `MPI_Allreduce` | Like Reduce, but result available on all processes    | Synchronisation checkpoints              |
| `MPI_Allgather` | Each process contributes; all receive the full array  | Replicating distributed data             |
| `MPI_Scatterv`  | Like Scatter but with variable chunk sizes per process| Uneven data distributions                |
| `MPI_Gatherv`   | Like Gather but with variable chunk sizes per process | Collecting unevenly distributed results  |

---

## Performance Results (reduce_sum)

| Processes | Time (s) | Speedup |
|-----------|----------|---------|
| 1         |          |         |
| 2         |          |         |
| 4         |          |         |
| 8         |          |         |

*(Fill in measured values when running the program.)*

---

## Challenges Faced

### 1. All Processes Must Call Collectives
Forgetting to call a collective operation on even one process causes the program to hang indefinitely, since all processes must participate.

**Solution:** Ensure every branch of the code (including non-root processes) reaches the collective call. Avoid placing collectives inside `if (rank == 0)` blocks.

### 2. Non-Divisible Array Sizes with MPI_Scatter
`MPI_Scatter` requires the array to divide evenly among processes. Passing an array of size not divisible by `size` produces incorrect results or crashes.

**Solution:** Use `MPI_Scatterv` with explicit `sendcounts` and `displs` arrays to handle remainders properly.

### 3. Root Buffer Sizing
In `MPI_Scatter`, the root's send buffer must hold `sendcount * size` elements total, and in `MPI_Gather` the receive buffer must be large enough for all incoming data.

**Solution:** Allocate root buffers as `malloc(N * sizeof(int))` for the full dataset, and only allocate the local portion on non-root processes.

### 4. Broadcasting x in Matrix-Vector Multiplication
It was initially unclear why the vector `x` should be broadcast rather than scattered among processes.

**Solution:** Since every process needs the entire vector `x` to compute its assigned rows of `A * x`, `MPI_Bcast` is correct. Scattering would give each process only a portion of `x`, making the multiplication impossible to complete locally.

### 5. Understanding sendcounts and displs in Scatterv
The `sendcounts` array specifies how many elements each process receives, and `displs` specifies the starting offset in the root's send buffer for each process.

**Solution:** Computed `displs[i]` as the running sum of all previous `sendcounts`, and assigned `sendcounts[i] = N/size + (i < N%size ? 1 : 0)` to distribute the remainder across the first few processes.
