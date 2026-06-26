# Sequential Floyd-Warshall

## Problem Description
Floyd-Warshall computes the shortest path between **every pair of vertices**
in a weighted directed graph. It works by iteratively relaxing distances
through each possible intermediate vertex k.

- **Input** : N×N adjacency matrix (weights; INF where no direct edge exists)
- **Output**: N×N shortest-path distance matrix
- **Complexity**: O(N³) time, O(N²) space

## Compilation

```bash
gcc -O2 -o sequential sequential.c -lm
```

## Usage

```bash
# Random graph of 1000 vertices
./sequential -n 1000

# From a file
./sequential -n 5 -i graph.txt
```

### Input File Format
```
5
0  3 -1  7 -1
-1  0  2 -1 -1
-1 -1  0  1 -1
-1 -1 -1  0  2
-1 -1 -1 -1  0
```
(-1 means no edge / INF)

## Example Output

```
=== Sequential Floyd-Warshall ===
Graph size : 1000 vertices
Execution time : 4.231048 seconds
Vertices       : 1000
Result saved to seq_result.bin
```

## Complexity Analysis
| N    | Operations (approx.) | Expected time |
|------|-----------------------|---------------|
| 100  | 1 × 10⁶               | < 0.01 s      |
| 500  | 125 × 10⁶             | ~0.3 s        |
| 1000 | 1 × 10⁹               | ~4 s          |
| 2000 | 8 × 10⁹               | ~30 s         |
