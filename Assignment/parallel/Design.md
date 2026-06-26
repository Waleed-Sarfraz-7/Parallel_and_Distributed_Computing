# Parallelisation Design — Floyd-Warshall

## Approach: MPI Collectives (Row-Striped Distribution)

### Data Distribution
- N×N matrix divided into horizontal strips
- Each process owns N/P rows
- Remainder rows go to last rank

### Communication Pattern
- MPI_Scatterv : distribute rows at start
- MPI_Bcast    : broadcast row k every iteration
- MPI_Gatherv  : collect results at end

### Algorithm Steps
1. Root generates graph
2. Scatter rows to all processes
3. For k=0..N-1: broadcast row k, all ranks relax local rows
4. Gather results at root
5. Verify correctness, write timing to CSV