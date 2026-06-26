# Lab 1: From Shared Memory to Distributed Memory with MPI

## Overview
This lab introduced distributed memory programming using the Message Passing Interface (MPI). Building on the shared-memory Pthreads approach from Lab 0, the goal was to write programs that can run across multiple processes — either on a single multicore machine or across a cluster of networked computers.

The lab covered the core MPI programming model (SPMD), point-to-point communication using `MPI_Send` and `MPI_Recv`, collective communication using `MPI_Bcast` and `MPI_Reduce`, and timing with `MPI_Wtime`. The counting problem from Lab 0 was reimplemented using MPI to allow direct performance comparison between shared-memory and distributed-memory parallelism.

---

## Files

### C Programs

**hello_mpi.c**
A basic MPI hello world program. Each process prints its rank and the total number of processes in the communicator. This exercise introduced the fundamental MPI boilerplate: `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`, and `MPI_Finalize`.

**pingpong.c**
A two-process ping-pong program that measures round-trip communication time. Process 0 and Process 1 exchange a counter value back and forth for a fixed number of iterations. Used to measure communication latency and understand the overhead of message passing compared to shared-memory operations.

**count_mpi.c**
Parallel counting program implemented using MPI. Each process independently generates and searches its own portion of the array, counts local occurrences of the target value (42), and then all local counts are combined into a global total using `MPI_Reduce`. This is the MPI equivalent of the Pthreads counting program from Lab 0.

**pi_mpi.c** *(Optional)*
Parallel estimation of π using numerical integration. Each process computes a partial sum over its assigned range of intervals, and `MPI_Reduce` is used to combine the results. The number of intervals is broadcast from rank 0 using `MPI_Bcast`.

---

## Compilation and Execution

### Installing MPI
```bash
sudo apt update
sudo apt install openmpi-bin openmpi-common libopenmpi-dev
mpirun --version
```

### Compiling MPI Programs
```bash
mpicc -O2 -o hello_mpi hello_mpi.c
mpicc -O2 -o pingpong pingpong.c
mpicc -O2 -o count_mpi count_mpi.c
mpicc -O2 -o pi_mpi pi_mpi.c -lm
```

### Running MPI Programs
```bash
mpirun -np 4 ./hello_mpi
mpirun -np 2 ./pingpong
mpirun -np 4 ./count_mpi
mpirun -np 4 ./pi_mpi
```

> The `-np` flag specifies the number of processes to launch. Vary this value (1, 2, 4, 8) to observe scaling behaviour.

---

## Example Output


![Screenshot 1](images/p1.png)
![Screenshot 2](images/p2.png)
![Screenshot 3](images/p3.png)
![Screenshot 4](images/p4.png)
![Screenshot 5](images/p5.png)
![Screenshot 6](images/p6.png)
![Screenshot 7](images/p7.png)



## Challenges Faced

### 1. Understanding the SPMD Model
In Pthreads, one program spawns multiple threads. In MPI, the same program is launched independently on every process. Initially it was unclear how to make different processes behave differently — the key is branching on `rank`.

**Solution:** Use `if (rank == 0)` to designate root process responsibilities and `else` branches for worker processes.

### 2. Avoiding Deadlocks in Ping-Pong
If both processes call `MPI_Send` before `MPI_Recv`, a deadlock can occur for large messages because neither process is ready to receive.

**Solution:** Ensure the communication order is consistent — one process sends first while the other receives first, then they swap roles.

### 3. Handling Uneven Data Distribution
When `N` is not perfectly divisible by the number of processes, some processes must handle one extra element.

**Solution:** Used the formula `if (rank < remainder) local_n = elements_per_proc + 1` to distribute the remainder across the first few processes.

### 4. Timing Accuracy
Using `clock()` (as in Lab 0) measures CPU time, not wall-clock time. In a multi-process program, this can be misleading.

**Solution:** Used `MPI_Wtime()` for wall-clock timing, combined with `MPI_Barrier` before the start time to ensure all processes begin measuring simultaneously.

### 5. Communication Overhead Compared to Pthreads
Even sending a single integer via `MPI_Send`/`MPI_Recv` takes microseconds, whereas updating a shared variable in Pthreads is nearly instantaneous (a memory write).

**Solution:** Minimise communication by having each process work independently on its own data, and only communicate once at the end using `MPI_Reduce`.
