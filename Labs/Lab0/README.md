# Lab 0: Foundations of Parallel Computing – Threads, Processes, and Linux Tools

## Overview
This lab introduced the fundamental concepts of parallel computing, including processes, threads, concurrency, and parallelism. The primary goal was to understand how modern multicore processors require programs to execute tasks simultaneously to improve performance.

The lab involved implementing both sequential and parallel programs in C and Python to count occurrences of a specific value in a large dataset. Parallelism was achieved using POSIX threads (Pthreads) in C, Python threading, and Python multiprocessing. The performance of each implementation was measured and compared to observe the effects of synchronization, thread overhead, and Python’s Global Interpreter Lock (GIL).

## Files- 
C Programs

count_seq.c
Sequential program that generates a large array of random integers and counts how many times a target value appears. This program serves as the baseline for performance comparison.

count_pthread.c
Parallel counting program implemented using POSIX threads (Pthreads). The array is divided into chunks, and each thread counts occurrences in its assigned portion. A mutex is used to safely update the shared global counter.

search_pthread.c
Parallel search program that finds the first index of a target value in an array. Multiple threads search simultaneously, and a shared flag is used to stop all threads once the target is found.

Python Programs

count_seq.py
Sequential Python implementation of the counting program using list comprehension and timing functions.

count_threads.py
Parallel counting program using Python threading. Demonstrates the effect of the Global Interpreter Lock (GIL), where multiple threads cannot execute CPU-bound tasks simultaneously.

count_mp.py
Parallel counting program using Python multiprocessing. Each process runs independently, allowing true parallelism and improved performance compared to threading.

## Compilation and Execution
Compiling C Programs
gcc -O2 -o count_seq count_seq.c
gcc -O2 -pthread -o count_pthread count_pthread.c
gcc -O2 -pthread -o search_pthread search_pthread.c

Run C programs
./count_seq
./count_pthread
./search_pthread

Run Python Programs
python3 count_seq.py
python3 count_threads.py
python3 count_mp.py
## Example Output
![Screenshot 1](images/p1.png)
![Screenshot 2](images/p2.png)
![Screenshot 3](images/p3.png)
![Screenshot 4](images/p4.png)
![Screenshot 5](images/p5.png)
![Screenshot 6](images/p6.png)

## Challenges Face
Challenges Faced
1. Race Conditions

When multiple threads updated the shared counter simultaneously, incorrect results occurred due to overlapping memory access.

Solution:
A mutex lock was used to protect the shared variable and ensure only one thread updated the counter at a time.

2. Thread Synchronization

Managing thread creation and termination required careful use of pthread_create() and pthread_join().

Solution:
Each thread was properly joined to ensure the main program waited for all threads to complete execution.

3. Python Global Interpreter Lock (GIL)

Python threading did not improve performance for CPU-bound tasks because only one thread executed at a time.

Solution:
Multiprocessing was used instead of threading to achieve true parallelism.

4. Performance Measurement

Measuring accurate execution time required proper use of timing functions.

Solution:

Used:

clock()
time.time()
time command
to measure program performance.