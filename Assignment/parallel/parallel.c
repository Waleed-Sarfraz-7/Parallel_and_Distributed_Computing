/*
 * Parallel Floyd-Warshall using MPI Collectives
 * -----------------------------------------------
 * Row-striped distribution: each process owns N/P rows.
 * For each k: owner broadcasts row k, all ranks relax local rows.
 *
 * Appends one row to results/timing_data.csv on every run.
 * Run the sequential version first (same -n) so seq_result.bin exists
 * for correctness checking, and so the CSV has the sequential baseline row.
 *
 * Usage:
 *   mpicc -O2 -o parallel/parallel parallel/parallel.c -lm
 *   mpirun --oversubscribe -np <P> ./parallel/parallel -n <N>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define INF      1e9
#define CSV_PATH "results/timing_data.csv"

/* ------------------------------------------------------------------ */
/*  Graph generation (same seed as sequential)                          */
/* ------------------------------------------------------------------ */

void generate_graph(double *dist, int n)
{
    srand(42);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (i == j)
                dist[i * n + j] = 0.0;
            else if (rand() % 10 < 3)
                dist[i * n + j] = (rand() % 99) + 1;
            else
                dist[i * n + j] = INF;
        }
}

void load_graph(double *dist, int n, const char *filename)
{
    FILE *f = fopen(filename, "r");
    if (!f) { perror("fopen"); MPI_Abort(MPI_COMM_WORLD, 1); }
    int file_n;
    (void)fscanf(f, "%d", &file_n);
    if (file_n != n) {
        fprintf(stderr, "Error: file has %d vertices but -n says %d\n", file_n, n);
        MPI_Abort(MPI_COMM_WORLD, 1);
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
/*  Helpers                                                             */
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

int verify_result(const double *par_dist, int n)
{
    FILE *f = fopen("seq_result.bin", "rb");
    if (!f) {
        printf("[Verify] seq_result.bin not found - skipping.\n");
        return -1;
    }
    double *seq = (double *)malloc((size_t)n * n * sizeof(double));
    fread(seq, sizeof(double), (size_t)n * n, f);
    fclose(f);
    int ok = 1;
    for (int i = 0; i < n * n; i++) {
        if (par_dist[i] >= INF && seq[i] >= INF) continue;
        if (fabs(par_dist[i] - seq[i]) > 1e-6) {
            printf("[Verify] MISMATCH at index %d: parallel=%.2f seq=%.2f\n",
                   i, par_dist[i], seq[i]);
            ok = 0; break;
        }
    }
    free(seq);
    return ok;
}

/* ------------------------------------------------------------------ */
/*  CSV helper — reads the sequential time from the CSV for this N      */
/* ------------------------------------------------------------------ */

/*
 * Looks for a row with ProblemSize=n and Processes=1 in the CSV and
 * returns the SequentialTime column (index 3). Returns -1 if not found.
 */
double read_seq_time_from_csv(int n)
{
    FILE *f = fopen(CSV_PATH, "r");
    if (!f) return -1.0;

    char line[256];
    /* skip header */
    if (!fgets(line, sizeof(line), f)) { fclose(f); return -1.0; }

    double seq_time = -1.0;
    while (fgets(line, sizeof(line), f)) {
        int    ps, procs;
        double par_t, seq_t, spd, eff;
        if (sscanf(line, "%d,%d,%lf,%lf,%lf,%lf",
                   &ps, &procs, &par_t, &seq_t, &spd, &eff) == 6) {
            if (ps == n && procs == 1) {
                seq_time = seq_t;
                break;
            }
        }
    }
    fclose(f);
    return seq_time;
}

void write_csv(int n, int procs, double par_time, double seq_time,
               double speedup, double efficiency)
{
    system("mkdir -p results");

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
/*  main                                                                */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int   n          = 0;
    char *input_file = NULL;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) i++;
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) input_file = argv[++i];
    }

    if (n <= 0) {
        if (rank == 0)
            fprintf(stderr, "Usage: mpirun --oversubscribe -np P %s -n N\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    /* ---- row distribution ---- */
    int rows_per_proc = n / size;
    int remainder     = n % size;

    int *sendcounts = (int *)malloc(size * sizeof(int));
    int *displs     = (int *)malloc(size * sizeof(int));
    int offset = 0;
    for (int r = 0; r < size; r++) {
        int local_rows  = rows_per_proc + (r == size - 1 ? remainder : 0);
        sendcounts[r]   = local_rows * n;
        displs[r]       = offset;
        offset         += sendcounts[r];
    }

    int my_rows      = rows_per_proc + (rank == size - 1 ? remainder : 0);
    int my_row_start = rank * rows_per_proc;

    /* ---- allocate ---- */
    double *full_dist  = NULL;
    double *local_dist = (double *)malloc((size_t)my_rows * n * sizeof(double));
    double *row_k      = (double *)malloc((size_t)n * sizeof(double));
    if (!local_dist || !row_k) {
        fprintf(stderr, "Rank %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- root builds graph ---- */
    if (rank == 0) {
        full_dist = (double *)malloc((size_t)n * n * sizeof(double));
        if (!full_dist) { perror("malloc"); MPI_Abort(MPI_COMM_WORLD, 1); }
        if (input_file) load_graph(full_dist, n, input_file);
        else            generate_graph(full_dist, n);
    }

    MPI_Scatterv(full_dist,  sendcounts, displs, MPI_DOUBLE,
                 local_dist, my_rows * n,         MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    /* ---- parallel Floyd-Warshall ---- */
    double t_start = MPI_Wtime();

    for (int k = 0; k < n; k++) {
        int owner = k / rows_per_proc;
        if (owner >= size) owner = size - 1;

        if (rank == owner) {
            int local_k = k - my_row_start;
            memcpy(row_k, &local_dist[local_k * n], n * sizeof(double));
        }
        MPI_Bcast(row_k, n, MPI_DOUBLE, owner, MPI_COMM_WORLD);

        for (int i = 0; i < my_rows; i++) {
            if (local_dist[i * n + k] >= INF) continue;
            for (int j = 0; j < n; j++) {
                double through_k = local_dist[i * n + k] + row_k[j];
                if (through_k < local_dist[i * n + j])
                    local_dist[i * n + j] = through_k;
            }
        }
    }

    double t_end   = MPI_Wtime();
    double elapsed = t_end - t_start;

    /* ---- gather ---- */
    MPI_Gatherv(local_dist, my_rows * n,          MPI_DOUBLE,
                full_dist,  sendcounts, displs,    MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    /* ---- max time across all ranks ---- */
    double max_time;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* ---- root: report, verify, write CSV ---- */
    if (rank == 0) {
        printf("=== Parallel Floyd-Warshall (MPI) ===\n");
        printf("Vertices         : %d\n",   n);
        printf("Processes        : %d\n",   size);
        printf("Execution time   : %.6f seconds\n", max_time);

        if (n <= 10) print_matrix(full_dist, n);

        if (n <= 500) {
            int ok = verify_result(full_dist, n);
            if      (ok == 1)  printf("[Verify] CORRECT\n");
            else if (ok == 0)  printf("[Verify] MISMATCH!\n");
        }

        /* read sequential time from CSV for speedup calculation */
        double seq_time = read_seq_time_from_csv(n);
        double speedup, efficiency;
        if (seq_time > 0.0) {
            speedup    = seq_time / max_time;
            efficiency = speedup  / size;
        } else {
            /* fallback if sequential row not found */
            speedup    = 1.0;
            efficiency = 1.0 / size;
            printf("[CSV] Warning: no sequential baseline found for N=%d. "
                   "Run sequential first.\n", n);
        }

        write_csv(n, size, max_time, seq_time > 0 ? seq_time : max_time,
                  speedup, efficiency);
        printf("Result appended to %s  (speedup=%.4fx, efficiency=%.4f)\n",
               CSV_PATH, speedup, efficiency);

        free(full_dist);
    }

    free(local_dist);
    free(row_k);
    free(sendcounts);
    free(displs);

    MPI_Finalize();
    return 0;
}
