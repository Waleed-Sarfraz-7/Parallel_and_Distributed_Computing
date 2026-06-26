/*
 * Sequential Floyd-Warshall Algorithm
 * ------------------------------------
 * Finds shortest paths between all pairs of vertices in a weighted graph.
 * Complexity: O(N^3)
 *
 * Appends one row to results/timing_data.csv on every run:
 *   ProblemSize, Processes, ParallelTime, SequentialTime, Speedup, Efficiency
 *
 * Usage: ./sequential -n <graph_size> [-i <input_file>]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INF 1e9
#define CSV_PATH "results/timing_data.csv"

/* ------------------------------------------------------------------ */
/*  Graph generation                                                    */
/* ------------------------------------------------------------------ */

void generate_graph(double *dist, int n)
{
    srand(42);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j)
                dist[i * n + j] = 0.0;
            else if (rand() % 10 < 3)
                dist[i * n + j] = (rand() % 99) + 1;
            else
                dist[i * n + j] = INF;
        }
    }
}

void load_graph(double *dist, int n, const char *filename)
{
    FILE *f = fopen(filename, "r");
    if (!f) { perror("fopen"); exit(1); }
    int file_n;
    (void)fscanf(f, "%d", &file_n);
    if (file_n != n) {
        fprintf(stderr, "Error: file has %d vertices but -n says %d\n", file_n, n);
        exit(1);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double v;
            (void)fscanf(f, "%lf", &v);
            dist[i * n + j] = (v < 0) ? INF : v;
        }
    fclose(f);
}

/* ------------------------------------------------------------------ */
/*  Core algorithm                                                      */
/* ------------------------------------------------------------------ */

void floyd_warshall(double *dist, int n)
{
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < n; i++) {
            if (dist[i * n + k] >= INF) continue;
            for (int j = 0; j < n; j++) {
                double through_k = dist[i * n + k] + dist[k * n + j];
                if (through_k < dist[i * n + j])
                    dist[i * n + j] = through_k;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/*  CSV helper                                                          */
/* ------------------------------------------------------------------ */

void write_csv(int n, int procs, double par_time, double seq_time,
               double speedup, double efficiency)
{
    system("mkdir -p results");

    /* write header only if file does not exist yet */
    FILE *check = fopen(CSV_PATH, "r");
    int needs_header = (check == NULL);
    if (check) fclose(check);

    FILE *f = fopen(CSV_PATH, "a");
    if (!f) { perror("Cannot open CSV"); return; }

    if (needs_header)
        fprintf(f, "ProblemSize,Processes,ParallelTime,SequentialTime,Speedup,Efficiency\n");

    fprintf(f, "%d,%d,%.6f,%.6f,%.4f,%.4f\n",
            n, procs, par_time, seq_time, speedup, efficiency);
    fclose(f);
}

/* ------------------------------------------------------------------ */
/*  Output helper                                                       */
/* ------------------------------------------------------------------ */

void print_matrix(const double *dist, int n)
{
    printf("\nShortest-distance matrix:\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (dist[i * n + j] >= INF) printf("%8s", "INF");
            else                        printf("%8.1f", dist[i * n + j]);
        }
        printf("\n");
    }
}

/* ------------------------------------------------------------------ */
/*  main                                                                */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    int   n          = 0;
    char *input_file = NULL;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) input_file = argv[++i];
    }

    if (n <= 0) {
        fprintf(stderr, "Usage: %s -n <size> [-i <input_file>]\n", argv[0]);
        return 1;
    }

    double *dist = (double *)malloc((size_t)n * n * sizeof(double));
    if (!dist) { perror("malloc"); return 1; }

    if (input_file) load_graph(dist, n, input_file);
    else            generate_graph(dist, n);

    /* --- time the algorithm --- */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    floyd_warshall(dist, n);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    printf("=== Sequential Floyd-Warshall ===\n");
    printf("Vertices       : %d\n", n);
    printf("Execution time : %.6f seconds\n", elapsed);

    if (n <= 10) print_matrix(dist, n);

    /* sequential baseline: procs=1, speedup=1.0, efficiency=1.0 */
    write_csv(n, 1, elapsed, elapsed, 1.0000, 1.0000);
    printf("Result appended to %s\n", CSV_PATH);

    /* save binary for parallel verification */
    if (n <= 500) {
        FILE *out = fopen("seq_result.bin", "wb");
        if (out) { fwrite(dist, sizeof(double), (size_t)n * n, out); fclose(out); }
    }

    free(dist);
    return 0;
}
