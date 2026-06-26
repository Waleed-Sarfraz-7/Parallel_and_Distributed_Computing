Lab 2: Point-to-Point Communication in MPI

Overview
This lab focused on point-to-point communication in MPI — the fundamental mechanism by which processes exchange data directly using MPI_Send and MPI_Recv.

The lab reinforced the SPMD (Single Program, Multiple Data) model, where all processes run the same program but behave differently based on their rank. It also introduced message tags, wildcards (MPI_ANY_SOURCE, MPI_ANY_TAG), and blocking communication.

The exercises progressed from simple send/receive operations to a full parallel sum using a master–worker model, followed by a custom gather and wildcard-based communication.

--------------------------------------------------

Files

send_recv.c
Demonstrates basic MPI_Send and MPI_Recv. One process sends data to another, which receives and prints it.

parallel_sum.c
Computes the sum from 1 to 1000 in parallel. Each process calculates a partial sum and sends it to process 0, which computes the final result. Includes timing.

custom_gather.c
Implements a manual gather using MPI_Send and MPI_Recv. Each worker sends an array to process 0, which receives and prints all data.

wildcard_recv.c
Uses MPI_ANY_SOURCE to receive messages in arbitrary order. Demonstrates non-deterministic communication.

pi_point_to_point.c (optional)
Computes π using point-to-point communication instead of MPI_Reduce.

--------------------------------------------------

Compilation

mpicc -O2 -o send_recv send_recv.c
mpicc -O2 -o parallel_sum parallel_sum.c
mpicc -O2 -o custom_gather custom_gather.c
mpicc -O2 -o wildcard_recv wildcard_recv.c
mpicc -O2 -o pi_point_to_point pi_point_to_point.c

--------------------------------------------------

Running

mpirun -np 4 ./send_recv
mpirun -np 4 ./parallel_sum
mpirun -np 4 ./custom_gather
mpirun -np 4 ./wildcard_recv
mpirun -np 4 ./pi_point_to_point

--------------------------------------------------

Point-to-Point Operations Summary

MPI_Send       - Sends data to another process (blocking)
MPI_Recv       - Receives data from another process (blocking)
MPI_ANY_SOURCE - Receive from any process
MPI_ANY_TAG    - Receive any message tag
Tags           - Used to identify messages
MPI_Status     - Stores sender and tag info

--------------------------------------------------

Performance Results (parallel_sum)

Processes | Time (s) | Speedup
1         |          |
2         |          |
4         |          |
8         |          |
16        |          |

--------------------------------------------------

## Example Output

![Screenshot 1](images/p1.png)
![Screenshot 2](images/p2.png)
![Screenshot 3](images/p3.png)
![Screenshot 4](images/p4.png)

Challenges Faced

1. Deadlocks
If processes wait on each other (e.g., all sending first), the program hangs.

Solution:
Ensure correct ordering of send/receive.

2. Mismatched Parameters
Wrong tags or ranks cause communication failure.

Solution:
Keep send/receive arguments consistent.

3. Buffer Size Issues
Receiving into a small buffer causes errors.

Solution:
Allocate enough memory.

4. Non-Deterministic Order
MPI_ANY_SOURCE leads to unpredictable receive order.

Solution:
Use MPI_Status to identify sender.

5. Load Imbalance
Work distribution may not be perfectly equal.

Solution:
Accept minor imbalance or improve distribution logic.

6. Manual Gather Complexity
Implementing gather manually is more complex than using MPI_Gather.

Solution:
Carefully manage buffers and loops.

--------------------------------------------------

Key Takeaways

- Point-to-point communication is powerful but low-level.
- Matching send/receive correctly is critical.
- Deadlocks are a real risk.
- Wildcards add flexibility but reduce predictability.
- Collective operations are easier and safer for many tasks.