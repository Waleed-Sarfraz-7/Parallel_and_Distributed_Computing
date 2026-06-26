/* ============================================================================
 * main_pth.c  --  Pthreads Monte Carlo ENSO Ensemble Simulator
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
 * Parallelisation: one Pthread per worker thread; M ensemble members are
 * partitioned into equal-sized chunks (data decomposition). Each thread
 * owns a disjoint range [start, end) of member indices and integrates
 * them independently with no inter-thread communication during integration.
 * A mutex-protected accumulator collects the El Nino counts at the end.
 *
 * Correctness guarantee: identical per-member PRNG seeding as
 * enso_sequential.c (splitmix64 from master seed), so output matches the
 * sequential baseline exactly at the same (M, sigma, seed).
 *
 * Build:
 *   gcc -O2 -Wall -std=c11 -o main_pth main_pth.c -lm -lpthread
 *
 * Usage:
 *   ./main_pth [M] [sigma] [seed] [num_threads]
 *     M           : ensemble size              (default 10000)
 *     sigma       : noise amplitude             (default 0.20)
 *     seed        : PRNG master seed            (default 42)
 *     num_threads : worker thread count         (default 4)
 * ========================================================================= */

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* -------------------------------------------------------------------------
 * Model parameters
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
 * PRNG  (xorshift128+ with Box-Muller Gaussian)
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
 * Per-member state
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
 * Shared data and synchronisation
 * ---------------------------------------------------------------------- */
typedef struct {
    int        id;           /* thread id                                   */
    int        start;        /* first member index this thread handles      */
    int        end;          /* one past last member index                  */
    member_t  *members;      /* shared member array                         */
    rng_t     *rngs;         /* shared rng array (each thread touches its   */
                             /* own slice only -- no race)                  */
    double    *ring_pool;    /* shared ring buffer pool                     */
    long       count;        /* El Nino count for this thread's slice       */
    double     t_integrate;  /* wall time spent in integrate loop           */
} thread_arg_t;

/* Mutex for the final accumulation step (Section 5 of the proposal) */
static pthread_mutex_t result_mutex = PTHREAD_MUTEX_INITIALIZER;
static long   global_count = 0;
static double global_peak_sum = 0.0;
static double global_peak_min;
static double global_peak_max;
static int    global_first = 1;

/* Per-thread wall-clock timing (for load-imbalance metric, Section 8.2) */
static double *thread_integrate_time;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* -------------------------------------------------------------------------
 * Thread worker function
 *
 * Each thread:
 *   1. Initialises its own member slice (first-touch -- no false sharing
 *      risk since members are struct-allocated per-index).
 *   2. Integrates its members independently (no synchronisation needed --
 *      the ensemble is embarrassingly parallel at the member level).
 *   3. Detects El Nino flags.
 *   4. Acquires the mutex once to add its partial count to the global
 *      total. The mutex is held for O(1) work only, minimising contention.
 * ---------------------------------------------------------------------- */
static void *thread_worker(void *arg) {
    thread_arg_t *a = (thread_arg_t *)arg;

    /* --- Phase 1: Init ------------------------------------------------ */
    for (int i = a->start; i < a->end; i++) {
        member_init(&a->members[i], &a->rngs[i],
                    &a->ring_pool[(size_t)i * (size_t)RING_LEN]);
    }

    /* --- Phase 2: Integrate (profiling target) ------------------------- */
    double t0 = now_s();
    for (int i = a->start; i < a->end; i++) {
        member_integrate(&a->members[i], &a->rngs[i]);
    }
    double t1 = now_s();
    thread_integrate_time[a->id] = t1 - t0;

    /* --- Phase 3: Detect ---------------------------------------------- */
    long   local_count    = 0;
    double local_peak_min = a->members[a->start].T_peak;
    double local_peak_max = a->members[a->start].T_peak;
    double local_peak_sum = 0.0;
    for (int i = a->start; i < a->end; i++) {
        member_detect(&a->members[i]);
        local_count += a->members[i].el_nino;
        double pk = a->members[i].T_peak;
        if (pk < local_peak_min) local_peak_min = pk;
        if (pk > local_peak_max) local_peak_max = pk;
        local_peak_sum += pk;
    }

    /* --- Phase 4: Mutex-protected accumulation ------------------------ */
    pthread_mutex_lock(&result_mutex);
    global_count    += local_count;
    global_peak_sum += local_peak_sum;
    if (global_first) {
        global_peak_min = local_peak_min;
        global_peak_max = local_peak_max;
        global_first    = 0;
    } else {
        if (local_peak_min < global_peak_min) global_peak_min = local_peak_min;
        if (local_peak_max > global_peak_max) global_peak_max = local_peak_max;
    }
    pthread_mutex_unlock(&result_mutex);

    return NULL;
}

/* -------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------- */
int main(int argc, char **argv) {
    int      M           = 10000;
    double   sigma       = 0.20;
    uint64_t master_seed = 42;
    int      num_threads = 4;

    if (argc > 1) M           = atoi(argv[1]);
    if (argc > 2) sigma       = atof(argv[2]);
    if (argc > 3) master_seed = (uint64_t)strtoull(argv[3], NULL, 10);
    if (argc > 4) num_threads = atoi(argv[4]);

    if (M <= 0 || num_threads <= 0) {
        fprintf(stderr, "M and num_threads must be positive\n");
        return EXIT_FAILURE;
    }
    if (num_threads > M) num_threads = M;

    SIGMA_RT  = sigma;
    S_STEPS   = (int)lround(FORECAST_YEARS / DT);
    RING_LEN  = (int)lround((PARAM_TAU_MONTHS / MONTHS_PER_YEAR) / DT);
    if (RING_LEN < 1) RING_LEN = 1;

    printf("============================================================\n");
    printf(" Pthreads ENSO Ensemble Simulator (Euler-Maruyama)\n");
    printf("============================================================\n");
    printf(" Ensemble size M        : %d\n", M);
    printf(" Noise amplitude sigma  : %.3f\n", sigma);
    printf(" Timestep dt (years)    : %.4f\n", DT);
    printf(" Forecast horizon       : %.2f year(s), %d steps/member\n",
           FORECAST_YEARS, S_STEPS);
    printf(" Delay tau              : %.1f months (%d ring slots)\n",
           PARAM_TAU_MONTHS, RING_LEN);
    printf(" Master seed            : %llu\n", (unsigned long long)master_seed);
    printf(" Pthreads               : %d\n", num_threads);
    printf("------------------------------------------------------------\n");

    /* Allocate shared arrays */
    member_t *members = (member_t *)malloc(sizeof(member_t) * (size_t)M);
    double   *ring_pool = (double *)malloc(sizeof(double) * (size_t)M * (size_t)RING_LEN);
    rng_t    *rngs    = (rng_t *)   malloc(sizeof(rng_t)    * (size_t)M);
    thread_integrate_time = (double *)calloc((size_t)num_threads, sizeof(double));

    if (!members || !ring_pool || !rngs || !thread_integrate_time) {
        fprintf(stderr, "Allocation failure\n"); return EXIT_FAILURE;
    }

    /* Seed each member's RNG sequentially (identical to sequential baseline)
     * This is DELIBERATELY sequential: member i must get the same seed
     * regardless of thread count, to guarantee output reproducibility. */
    {
        uint64_t sm = master_seed;
        for (int i = 0; i < M; i++) {
            rng_seed(&rngs[i], splitmix64(&sm));
        }
    }

    /* Create thread arguments: partition M members across num_threads */
    pthread_t    *threads = (pthread_t *)   malloc(sizeof(pthread_t)    * (size_t)num_threads);
    thread_arg_t *args    = (thread_arg_t *)malloc(sizeof(thread_arg_t) * (size_t)num_threads);
    if (!threads || !args) { fprintf(stderr, "Thread alloc failure\n"); return EXIT_FAILURE; }

    int chunk = M / num_threads;
    for (int t = 0; t < num_threads; t++) {
        args[t].id        = t;
        args[t].start     = t * chunk;
        args[t].end       = (t == num_threads - 1) ? M : (t + 1) * chunk;
        args[t].members   = members;
        args[t].rngs      = rngs;
        args[t].ring_pool = ring_pool;
        args[t].count     = 0;
        args[t].t_integrate = 0.0;
    }

    /* Launch and join */
    double wall_start = now_s();
    for (int t = 0; t < num_threads; t++)
        pthread_create(&threads[t], NULL, thread_worker, &args[t]);
    for (int t = 0; t < num_threads; t++)
        pthread_join(threads[t], NULL);
    double wall_end = now_s();

    /* Load-imbalance metric */
    double t_min = thread_integrate_time[0], t_max = thread_integrate_time[0];
    for (int t = 1; t < num_threads; t++) {
        if (thread_integrate_time[t] < t_min) t_min = thread_integrate_time[t];
        if (thread_integrate_time[t] > t_max) t_max = thread_integrate_time[t];
    }
    double wall_total    = wall_end - wall_start;
    double p_el_nino     = (double)global_count / (double)M;
    double peak_mean     = global_peak_sum / (double)M;
    double imbalance     = (wall_total > 0) ? (t_max - t_min) / wall_total : 0.0;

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
    for (int t = 0; t < num_threads; t++)
        printf("   thread %2d integrate: %.6f s\n", t, thread_integrate_time[t]);
    printf(" Imbalance fraction : %.4f\n", imbalance);
    printf("============================================================\n");
    printf("HARNESS_CSV,%d,%.6f,%llu,%d,%.6f,%ld,%.6f,%.6f,%.4f\n",
           M, sigma, (unsigned long long)master_seed, num_threads,
           p_el_nino, global_count, wall_total, t_max - t_min, imbalance);

    free(members); free(ring_pool); free(rngs);
    free(threads); free(args); free(thread_integrate_time);
    pthread_mutex_destroy(&result_mutex);
    return EXIT_SUCCESS;
}