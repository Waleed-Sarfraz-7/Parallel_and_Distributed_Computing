/* ============================================================================
 * main_mpi.c  --  MPI Monte Carlo ENSO Ensemble Simulator
 *
 * Parallel and Distributed Computing -- Semester Project
 * Waleed Sarfraz | 2023-CS-102 | UET Lahore
 *
 * Model:
 *   dT/dt = a*T(t) - b*T(t-tau) + sigma*xi(t)   [Battisti & Hirst, 1989]
 *
 * Numerical scheme: Euler-Maruyama (Higham, 2001)
 *   T(t+dt) = T(t) + [a*T(t) - b*T(t-tau)]*dt + sigma*xi*sqrt(dt)
 *
 * Parallelisation strategy: data decomposition across MPI processes.
 * - Rank 0 (root) partitions M members across all P processes.
 * - Each process independently integrates its local_M members.
 * - MPI_Reduce with MPI_SUM gathers El Nino counts to rank 0.
 * - MPI_Reduce with MPI_MIN/MAX gathers peak SST statistics.
 * - No communication occurs during integration -- the ensemble is
 *   embarrassingly parallel at the member level.
 *
 * Correctness guarantee: each process seeds its members using the SAME
 * splitmix64 derivation as enso_sequential.c (global member index i is
 * seeded from master_seed deterministically), so output matches the
 * sequential baseline exactly at the same (M, sigma, seed).
 *
 * Build:
 *   mpicc -O2 -Wall -std=c11 -o main_mpi main_mpi.c -lm
 *   OR (if mpicc is not on PATH):
 *   gcc -O2 -Wall -std=c11 -I/usr/lib/x86_64-linux-gnu/openmpi/include \
 *       -L/usr/lib/x86_64-linux-gnu/openmpi/lib \
 *       -o main_mpi main_mpi.c -lmpi -lm
 *
 * Usage:
 *   mpirun -np 4 ./main_mpi [M] [sigma] [seed]
 *     M     : ensemble size   (default 10000)
 *     sigma : noise amplitude  (default 0.20)
 *     seed  : PRNG master seed (default 42)
 * ========================================================================= */

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <mpi.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* -------------------------------------------------------------------------
 * Model parameters (identical to sequential baseline)
 * ---------------------------------------------------------------------- */
#define PARAM_A           0.25
#define PARAM_B           1.20
#define PARAM_TAU_MONTHS  6.0
#define DT                (1.0/360.0)
#define FORECAST_YEARS    5.0
#define EL_NINO_THRESHOLD 0.50
#define CLIMO_MEAN        0.0
#define CLIMO_SPINUP_SD   0.1
#define MONTHS_PER_YEAR   12.0

static int    S_STEPS;
static int    RING_LEN;
static double SIGMA_RT = 0.20;

/* -------------------------------------------------------------------------
 * PRNG  (identical to sequential baseline for reproducibility)
 * ---------------------------------------------------------------------- */
typedef struct {
    uint64_t s[2];
    int      has_spare;
    double   spare;
} rng_t;

static uint64_t splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t sm = seed;
    r->s[0] = splitmix64(&sm);
    r->s[1] = splitmix64(&sm);
    if (!r->s[0] && !r->s[1]) r->s[0] = 1;
    r->has_spare = 0; r->spare = 0.0;
}

static uint64_t xsr128(rng_t *r) {
    uint64_t x = r->s[0], y = r->s[1];
    r->s[0] = y;
    x ^= x << 23; x ^= x >> 17; x ^= y ^ (y >> 26);
    r->s[1] = x;
    return x + y;
}

static double rng_uniform(rng_t *r) {
    double u = (double)(xsr128(r) >> 11) * (1.0/9007199254740992.0);
    return u <= 0.0 ? 1e-12 : u;
}

static double rng_normal(rng_t *r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u1 = rng_uniform(r), u2 = rng_uniform(r);
    double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(2.0 * M_PI * u2);
    r->has_spare = 1;
    return mag * cos(2.0 * M_PI * u2);
}

/* -------------------------------------------------------------------------
 * Per-member state (identical to sequential baseline)
 * ---------------------------------------------------------------------- */
typedef struct {
    double *ring;
    int     ring_pos;
    double  T;
    double  T_peak;
    int     el_nino;
} member_t;

static void member_init(member_t *m, rng_t *rng, double *ring_slot) {
    m->ring     = ring_slot;
    m->T        = CLIMO_MEAN + CLIMO_SPINUP_SD * rng_normal(rng);
    m->ring_pos = 0;
    for (int i = 0; i < RING_LEN; i++) m->ring[i] = m->T;
    m->T_peak   = m->T;
    m->el_nino  = 0;
}

static void member_integrate(member_t *m, rng_t *rng) {
    const double sqdt = sqrt(DT);
    for (int s = 0; s < S_STEPS; s++) {
        double T_del  = m->ring[m->ring_pos];
        double xi     = rng_normal(rng);
        double drift  = (PARAM_A * m->T - PARAM_B * T_del) * DT;
        double diff   = SIGMA_RT * xi * sqdt;
        m->ring[m->ring_pos] = m->T;
        m->ring_pos = (m->ring_pos + 1) % RING_LEN;
        m->T += drift + diff;
        if (m->T > m->T_peak) m->T_peak = m->T;
    }
}

static void member_detect(member_t *m) {
    m->el_nino = (m->T_peak > EL_NINO_THRESHOLD) ? 1 : 0;
}

/* -------------------------------------------------------------------------
 * Utility
 * ---------------------------------------------------------------------- */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* -------------------------------------------------------------------------
 * Seed derivation helper: advance splitmix64 n times from a starting state.
 * Used to give each process the correct per-member seeds without all
 * processes needing to allocate or iterate over the full M-member array.
 *
 * Process rank r owns global member indices [start_r, end_r).
 * To get member i's seed, we need the i-th output of splitmix64 from
 * master_seed. We advance the state (i) times. For large M this is O(M)
 * total across all processes; since each process only advances to its own
 * starting index, the total work is still O(M) summed.
 * ---------------------------------------------------------------------- */
static uint64_t advance_splitmix(uint64_t master_seed, int steps) {
    uint64_t state = master_seed;
    for (int i = 0; i < steps; i++) splitmix64(&state);
    return state;
}

/* -------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------- */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Parse arguments (all ranks read same argv) */
    int      M           = 10000;
    double   sigma       = 0.20;
    uint64_t master_seed = 42;

    if (argc > 1) M           = atoi(argv[1]);
    if (argc > 2) sigma       = atof(argv[2]);
    if (argc > 3) master_seed = (uint64_t)strtoull(argv[3], NULL, 10);

    SIGMA_RT  = sigma;
    S_STEPS   = (int)lround(FORECAST_YEARS / DT);
    RING_LEN  = (int)lround((PARAM_TAU_MONTHS / MONTHS_PER_YEAR) / DT);
    if (RING_LEN < 1) RING_LEN = 1;

    /* Partition M members across size processes.
     * Rank r owns members [start, end). Last rank gets any remainder. */
    int chunk   = M / size;
    int start   = rank * chunk;
    int end     = (rank == size - 1) ? M : start + chunk;
    int local_M = end - start;

    if (rank == 0) {
        printf("============================================================\n");
        printf(" MPI ENSO Ensemble Simulator (Euler-Maruyama)\n");
        printf("============================================================\n");
        printf(" Ensemble size M        : %d\n", M);
        printf(" Noise amplitude sigma  : %.3f\n", sigma);
        printf(" Timestep dt (years)    : %.4f\n", DT);
        printf(" Forecast horizon       : %.2f year(s), %d steps/member\n",
               FORECAST_YEARS, S_STEPS);
        printf(" Delay tau              : %.1f months (%d ring slots)\n",
               PARAM_TAU_MONTHS, RING_LEN);
        printf(" Master seed            : %llu\n", (unsigned long long)master_seed);
        printf(" MPI processes          : %d\n", size);
        printf("------------------------------------------------------------\n");
        fflush(stdout);
    }

    /* Allocate local arrays for this process's slice */
    member_t *members   = (member_t *)malloc(sizeof(member_t) * (size_t)local_M);
    double   *ring_pool = (double *)  malloc(sizeof(double) * (size_t)local_M * (size_t)RING_LEN);
    rng_t    *rngs      = (rng_t *)   malloc(sizeof(rng_t)   * (size_t)local_M);

    if (!members || !ring_pool || !rngs) {
        fprintf(stderr, "Rank %d: allocation failure\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Derive per-member seeds.
     * Member i globally uses the (i+1)-th splitmix64 output from master_seed.
     * Each process starts the splitmix chain at member 'start', so it
     * advances past the first 'start' outputs of the master chain, then
     * draws one seed per local member. This produces IDENTICAL seeds to the
     * sequential baseline's loop:
     *   for (int i = 0; i < M; i++) { member_seed = splitmix64(&sm); }
     */
    {
        uint64_t sm = advance_splitmix(master_seed, start);
        for (int i = 0; i < local_M; i++) {
            rng_seed(&rngs[i], splitmix64(&sm));
        }
    }

    /* Barrier before timing to align all processes */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_wall_start = now_s();

    /* --- Phase 1: Init -------------------------------------------------- */
    for (int i = 0; i < local_M; i++) {
        member_init(&members[i], &rngs[i],
                    &ring_pool[(size_t)i * (size_t)RING_LEN]);
    }

    /* --- Phase 2: Integrate (each process works independently) ----------- */
    double t_int_start = now_s();
    for (int i = 0; i < local_M; i++) {
        member_integrate(&members[i], &rngs[i]);
    }
    double t_int_end = now_s();

    /* --- Phase 3: Detect ------------------------------------------------- */
    long   local_count    = 0;
    double local_peak_min = members[0].T_peak;
    double local_peak_max = members[0].T_peak;
    double local_peak_sum = 0.0;
    for (int i = 0; i < local_M; i++) {
        member_detect(&members[i]);
        local_count += members[i].el_nino;
        double pk = members[i].T_peak;
        if (pk < local_peak_min) local_peak_min = pk;
        if (pk > local_peak_max) local_peak_max = pk;
        local_peak_sum += pk;
    }

    /* --- Phase 4: Reduce to rank 0 --------------------------------------- */
    /* MPI_Reduce with MPI_SUM/MIN/MAX -- no locks needed, handled by MPI */
    long   global_count    = 0;
    double global_peak_min = 0.0;
    double global_peak_max = 0.0;
    double global_peak_sum = 0.0;

    MPI_Reduce(&local_count,    &global_count,    1, MPI_LONG,   MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_peak_min, &global_peak_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_peak_max, &global_peak_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_peak_sum, &global_peak_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* Gather per-process integrate times to rank 0 for load-imbalance */
    double local_int_time = t_int_end - t_int_start;
    double *all_int_times = NULL;
    if (rank == 0) all_int_times = (double *)malloc(sizeof(double) * (size_t)size);
    MPI_Gather(&local_int_time, 1, MPI_DOUBLE,
               all_int_times,  1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_wall_end = now_s();

    /* --- Report (rank 0 only) -------------------------------------------- */
    if (rank == 0) {
        double wall_total = t_wall_end - t_wall_start;
        double p_el_nino  = (double)global_count / (double)M;
        double peak_mean  = global_peak_sum / (double)M;

        double t_min = all_int_times[0], t_max = all_int_times[0];
        for (int r = 1; r < size; r++) {
            if (all_int_times[r] < t_min) t_min = all_int_times[r];
            if (all_int_times[r] > t_max) t_max = all_int_times[r];
        }
        double imbalance = (wall_total > 0) ? (t_max - t_min) / wall_total : 0.0;

        printf(" Results\n");
        printf("------------------------------------------------------------\n");
        printf(" P(El Nino | T_peak > %.2f C) = %.4f  (%ld / %d members)\n",
               EL_NINO_THRESHOLD, p_el_nino, global_count, M);
        printf(" Peak SST anomaly: min=%.4f  mean=%.4f  max=%.4f\n",
               global_peak_min, peak_mean, global_peak_max);
        printf("------------------------------------------------------------\n");
        printf(" Timing\n");
        printf("------------------------------------------------------------\n");
        printf(" Wall-clock total   : %.6f s\n", wall_total);
        for (int r = 0; r < size; r++)
            printf("   rank %2d integrate : %.6f s\n", r, all_int_times[r]);
        printf(" Imbalance fraction : %.4f\n", imbalance);
        printf("============================================================\n");
        printf("HARNESS_CSV,%d,%.6f,%llu,%d,%.6f,%ld,%.6f,%.6f,%.4f\n",
               M, sigma, (unsigned long long)master_seed, size,
               p_el_nino, global_count, wall_total, t_max - t_min, imbalance);

        free(all_int_times);
    }

    free(members); free(ring_pool); free(rngs);
    MPI_Finalize();
    return EXIT_SUCCESS;
}