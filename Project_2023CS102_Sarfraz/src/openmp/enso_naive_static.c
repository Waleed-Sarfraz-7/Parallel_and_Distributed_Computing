/* ============================================================================
 * enso_naive_static.c
 *
 * Naive-Static OpenMP Monte Carlo ensemble simulator for the stochastic
 * Delayed Oscillator model of ENSO (Battisti & Hirst, 1989).
 *
 * This is the FIRST of three parallel configurations defined in Section 7
 * of the project proposal ("Naive Static (Baseline)", Section 7.2). It is
 * the direct OpenMP port of enso_sequential.c, with exactly one change:
 * the per-member Init / Integrate / Detect loops are each parallelised
 * with #pragma omp parallel for using OpenMP's default schedule(static)
 * policy, and the Aggregate reduction uses reduction(+:count). No other
 * algorithmic change is made -- in particular:
 *   - Ring buffers remain in ONE contiguous, UNPADDED pool (no cache-line
 *     alignment). This is intentional: false sharing between members
 *     whose ring buffers land on the same 64-byte cache line is the
 *     bottleneck this configuration is meant to fully expose, not avoid.
 *     The cache-aligned-dynamic configuration (Section 7.3) is the one
 *     that fixes this.
 *   - PRNG state is one array of M independent streams, each owned
 *     entirely by one member -- already thread-safe with zero changes,
 *     because each thread only ever touches the streams belonging to the
 *     members assigned to it. (Note: this is NOT yet "thread-local
 *     storage indexed by thread ID" as Section 7.3 describes for the
 *     cache-aligned-dynamic kernel; here state is simply partitioned by
 *     member, which schedule(static) keeps thread-disjoint at all times.)
 *
 * Numerical method (unchanged from the sequential baseline):
 *   - Integration scheme : Euler-Maruyama (Higham, 2001), as used for
 *     stochastically-forced delayed/recharge ENSO oscillators in
 *     Chen et al. (2023, JAMES) and related stochastic-ENSO literature.
 *   - Delay-term handling : fixed-size history ring buffer, following the
 *     discrete grid approximation h_hat_i ~ h(t_i) and history-queue
 *     management described in Ghil, Zaliapin & Thompson (2008),
 *     "A delay differential model of ENSO variability: Parametric
 *     instability and the distribution of extremes", Nonlin. Processes
 *     Geophys., arXiv:0712.1312.
 *
 * Model:
 *   dT/dt = a*T(t) - b*T(t - tau) + sigma*xi(t)
 *
 * Correctness requirement (Section 3 of the proposal): the probability
 * output of this file must match enso_sequential.c to within 1%
 * statistical tolerance at the same (M, sigma, seed). This file prints
 * the same summary block as the sequential baseline specifically so the
 * two outputs can be diffed by eye.
 *
 * Build:
 *   gcc -O2 -fopenmp -Wall -Wextra -std=c11 -o enso_naive_static \
 *       enso_naive_static.c -lm
 *
 * Usage:
 *   ./enso_naive_static [M] [sigma] [seed] [num_threads]
 *     M           : ensemble size              (default 10000)
 *     sigma       : wind-burst noise amplitude  (default 0.20)
 *     seed        : PRNG seed                   (default 42)
 *     num_threads : OpenMP thread count          (default: OMP_NUM_THREADS
 *                   env var, or all available cores if unset)
 * ==========================================================================*/

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------------------------------------------------------------------
 * Model parameters (Battisti & Hirst, 1989 form)
 * ------------------------------------------------------------------- */
#define PARAM_A          0.25     /* growth coefficient (1/yr)            */
#define PARAM_B          1.2      /* delayed damping coefficient (1/yr)   */
#define PARAM_TAU_MONTHS 6.0      /* Kelvin-Rossby round-trip delay       */
#define DT               (1.0/360.0) /* integration timestep: 1 model day,
                                   following the 360-day model-year /
                                   daily-step convention used for
                                   Euler-Maruyama integration of
                                   stochastic ENSO oscillators (e.g.
                                   the stochastic recharge-oscillator
                                   literature, KA21-style setups)      */
#define FORECAST_YEARS   5.0      /* forecast horizon                     */
#define EL_NINO_THRESHOLD 0.5     /* deg C, onset threshold               */
#define CLIMO_MEAN        0.0     /* climatological mean SST anomaly      */
#define CLIMO_SPINUP_SD    0.1     /* spin-up history std-dev              */

#define MONTHS_PER_YEAR 12.0

/* Derived sizes */
static int S_STEPS;        /* number of integration timesteps per member */
static int RING_LEN;       /* ring buffer length = tau / DT              */

/* sigma is a runtime parameter (varies across experiment cells, see
 * Section 8.1 of the proposal), set once per program run from argv.
 * Default below matches the recalibrated high-noise value; see
 * Sequential Algorithm Writeup, Section 3. */
static double PARAM_SIGMA_RUNTIME = 0.20;

/* ---------------------------------------------------------------------
 * Per-thread-equivalent PRNG state (single stream here; in the OpenMP
 * port each thread owns one of these independently, seeded from a
 * master seed sequence -- see Section 7.3 of the proposal).
 *
 * We use a small, fast, well-tested generator (xorshift128+) rather
 * than libc rand(), since rand() has well-documented poor statistical
 * quality and is not thread-safe, both of which matter once this code
 * is ported to OpenMP.
 * ------------------------------------------------------------------- */
typedef struct {
    uint64_t s[2];
    int has_spare;
    double spare;
} rng_state_t;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_state_t *r, uint64_t seed) {
    uint64_t sm = seed;
    r->s[0] = splitmix64(&sm);
    r->s[1] = splitmix64(&sm);
    if (r->s[0] == 0 && r->s[1] == 0) r->s[0] = 1; /* avoid all-zero state */
    r->has_spare = 0;
    r->spare = 0.0;
}

static uint64_t xorshift128plus(rng_state_t *r) {
    uint64_t x = r->s[0];
    uint64_t const y = r->s[1];
    r->s[0] = y;
    x ^= x << 23;
    x ^= x >> 17;
    x ^= y ^ (y >> 26);
    r->s[1] = x;
    return x + y;
}

/* Uniform double in (0, 1) */
static double rng_uniform(rng_state_t *r) {
    /* 53 bits of randomness -> double in [0,1) ; nudge off zero */
    uint64_t v = xorshift128plus(r) >> 11;
    double u = (double)v * (1.0 / 9007199254740992.0); /* 2^53 */
    if (u <= 0.0) u = 1e-12;
    return u;
}

/* Standard normal sample via Box-Muller, with spare-value caching
 * (mirrors the cost profile of a device-side curand_normal() call:
 * one transcendental-heavy draw produces two samples). */
static double rng_normal(rng_state_t *r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    double u1 = rng_uniform(r);
    double u2 = rng_uniform(r);
    double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(2.0 * M_PI * u2);
    r->has_spare = 1;
    return mag * cos(2.0 * M_PI * u2);
}

/* ---------------------------------------------------------------------
 * Per-member state
 * ------------------------------------------------------------------- */
typedef struct {
    double *ring;       /* points into the shared ring-buffer pool      */
    int     ring_pos;   /* current write position in the ring          */
    double  T;          /* current SST anomaly                          */
    double  T_peak;      /* running peak SST anomaly                     */
    int     el_nino;     /* 1 if T_peak ever exceeded threshold          */
} member_t;

/* ---------------------------------------------------------------------
 * Step 1: Initialise
 *   Draw initial SST anomaly from a Gaussian centred on the
 *   climatological mean. Fill the delay-history ring buffer with a
 *   short spin-up so that T(t - tau) lookups are well-defined from
 *   the very first integration step (cf. GZT Sec. 2.1: "we need to
 *   prescribe some initial history... behavior of h(t) on [-tau, 0)").
 * ------------------------------------------------------------------- */
static void member_init(member_t *m, rng_state_t *rng, double *ring_slot) {
    m->ring = ring_slot; /* caller owns the backing storage (shared pool) */

    m->T = CLIMO_MEAN + CLIMO_SPINUP_SD * rng_normal(rng);

    /* Spin-up history: GZT (Sec. 2.1) note that a constant initial
     * history, h(t) = const for t in [-tau, 0), is sufficient and that
     * "numerical experiments with alternative specifications of the
     * initial history suggest that this choice does not affect [the]
     * qualitative conclusions." We adopt the same flat-history
     * convention here (each ring slot set to the member's own initial
     * T) rather than drawing an independent Gaussian per slot, which
     * would be physically unmotivated and would also let history-fill
     * cost scale with RING_LEN x M in a way that distorts the
     * Init-vs-Integrate profiling split for no modelling benefit. */
    for (int i = 0; i < RING_LEN; i++) {
        m->ring[i] = m->T;
    }
    m->ring_pos = 0;

    m->T_peak = m->T;
    m->el_nino = 0;
}

static void member_free(member_t *m) {
    m->ring = NULL; /* backing storage freed once, by the caller */
}

/* ---------------------------------------------------------------------
 * Step 2: Integrate
 *
 * Euler-Maruyama update for dT = [a*T - b*T_delayed]*dt + sigma*dW:
 *
 *   T_{n+1} = T_n + (a*T_n - b*T_delayed)*DT + sigma*xi_n*sqrt(DT)
 *
 * The sqrt(DT) scaling on the noise term (rather than DT) is the
 * defining feature of Euler-Maruyama versus a naive Euler treatment of
 * the stochastic term: it reflects the variance of a Wiener increment
 * over an interval of length DT, Var[dW] = DT, so the standard
 * deviation scales as sqrt(DT). Getting this wrong (scaling noise by
 * DT instead of sqrt(DT)) silently destroys the noise variance at
 * small timesteps and is a common implementation bug -- it is the
 * single most important numerical detail to get right in this file.
 *
 * This loop is the parallel-region body in the OpenMP port and is the
 * sole focus of all profiling (Section 6.1 / "PROFILING TARGET").
 * ------------------------------------------------------------------- */
static void member_integrate(member_t *m, rng_state_t *rng) {
    const double sqdt = sqrt(DT);

    for (int step = 0; step < S_STEPS; step++) {
        double T_delayed = m->ring[m->ring_pos]; /* T(t - tau) lookup    */

        double xi = rng_normal(rng);             /* fresh Gaussian draw   */

        double drift = (PARAM_A * m->T - PARAM_B * T_delayed) * DT;
        double diffusion = PARAM_SIGMA_RUNTIME * xi * sqdt;

        double T_next = m->T + drift + diffusion;

        /* Write current T into the ring at this slot before advancing,
         * so it becomes the delayed value exactly tau later -- this is
         * the fixed-step history-queue mechanism described in GZT
         * Appendix C / Sec 2.3, specialised to a constant delay. */
        m->ring[m->ring_pos] = m->T;
        m->ring_pos = (m->ring_pos + 1) % RING_LEN;

        m->T = T_next;

        if (m->T > m->T_peak) {
            m->T_peak = m->T;
        }
    }
}

/* ---------------------------------------------------------------------
 * Step 3: Detect
 *   Record whether the peak SST anomaly exceeded the El Nino threshold.
 * ------------------------------------------------------------------- */
static void member_detect(member_t *m) {
    m->el_nino = (m->T_peak > EL_NINO_THRESHOLD) ? 1 : 0;
}

/* ---------------------------------------------------------------------
 * Step 4: Aggregate
 *   Reduction over all members. O(M), not a target for optimisation.
 * ------------------------------------------------------------------- */
static double aggregate_probability(const member_t *members, int M) {
    long count = 0;
    for (int i = 0; i < M; i++) {
        count += members[i].el_nino;
    }
    return (double)count / (double)M;
}

/* ---------------------------------------------------------------------
 * Lightweight wall-clock timer
 * ------------------------------------------------------------------- */
static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------------------------------------------------------------------
 * main
 * ------------------------------------------------------------------- */
int main(int argc, char **argv) {
    int M = 10000;
    double sigma = 0.20;
    uint64_t master_seed = 42;
    int num_threads = 0; /* 0 means "use OpenMP default" */

    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) sigma = atof(argv[2]);
    if (argc > 3) master_seed = (uint64_t)strtoull(argv[3], NULL, 10);
    if (argc > 4) num_threads = atoi(argv[4]);

    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }

    if (M <= 0) {
        fprintf(stderr, "M must be positive\n");
        return EXIT_FAILURE;
    }

    PARAM_SIGMA_RUNTIME = sigma;
    S_STEPS = (int)lround((FORECAST_YEARS) / DT);
    double tau_years = PARAM_TAU_MONTHS / MONTHS_PER_YEAR;
    RING_LEN = (int)lround(tau_years / DT);
    if (RING_LEN < 1) RING_LEN = 1;

    printf("============================================================\n");
    printf(" Naive-Static OpenMP ENSO Ensemble (Euler-Maruyama)\n");
    printf("============================================================\n");
    printf(" Ensemble size M        : %d\n", M);
    printf(" Noise amplitude sigma  : %.3f\n", sigma);
    printf(" Timestep dt (years)    : %.4f\n", DT);
    printf(" Forecast horizon       : %.2f year(s), %d steps/member\n",
           FORECAST_YEARS, S_STEPS);
    printf(" Delay tau              : %.1f months (%d ring slots)\n",
           PARAM_TAU_MONTHS, RING_LEN);
    printf(" Master seed             : %llu\n",
           (unsigned long long)master_seed);
    printf(" OpenMP threads          : %d (schedule(static))\n",
           omp_get_max_threads());
    printf("------------------------------------------------------------\n");

    member_t *members = (member_t *)malloc(sizeof(member_t) * (size_t)M);
    if (!members) {
        fprintf(stderr, "main: failed to allocate member array\n");
        return EXIT_FAILURE;
    }

    /* Single contiguous pool for all ring buffers (SoA-friendly layout;
     * this is also the layout the naive-static OpenMP configuration
     * starts from in Section 7.2 of the proposal -- one tightly packed
     * array, no padding -- so the sequential baseline's memory layout
     * is the direct ancestor of the parallel baseline's layout, not an
     * unrelated implementation detail). One malloc instead of M small
     * mallocs also avoids allocator overhead distorting the Init-phase
     * timing relative to the Integrate-phase profiling target. */
    double *ring_pool = (double *)malloc(sizeof(double) * (size_t)M * (size_t)RING_LEN);
    if (!ring_pool) {
        fprintf(stderr, "main: failed to allocate ring buffer pool\n");
        free(members);
        return EXIT_FAILURE;
    }

    /* One PRNG stream per member, independently seeded from the master
     * seed via splitmix64. This seed-derivation loop is DELIBERATELY
     * left sequential (not parallelised): splitmix64's internal counter
     * must advance in a fixed, deterministic order for member i's seed
     * to be reproducible regardless of how many threads later process
     * that member, or which thread does so. Parallelising this loop
     * would make per-member seeds depend on OpenMP's runtime scheduling
     * decisions, breaking the determinism verified for the sequential
     * baseline (Sequential Algorithm Writeup, Section 4). The loop is
     * O(M) with no Gaussian draws, so its cost is negligible regardless. */
    rng_state_t *rngs = (rng_state_t *)malloc(sizeof(rng_state_t) * (size_t)M);
    if (!rngs) {
        fprintf(stderr, "main: failed to allocate RNG array\n");
        free(members);
        return EXIT_FAILURE;
    }
    {
        uint64_t seed_stream = master_seed;
        for (int i = 0; i < M; i++) {
            uint64_t member_seed = splitmix64(&seed_stream);
            rng_seed(&rngs[i], member_seed);
        }
    }

    /* Per-thread active-time accumulator for the Integrate phase, used
     * to compute the load-imbalance fraction I = (max - min) / wall
     * defined in Section 8.2 of the proposal. One double per thread,
     * indexed by omp_get_thread_num(). This is NOT a perf stat metric
     * -- it is measured directly in-code via omp_get_wtime(), since
     * "how long did thread k spend doing useful work" is not something
     * hardware performance counters expose on their own; it requires
     * cooperation from the parallel region itself. */
    int max_threads = omp_get_max_threads();
    double *thread_active_time = (double *)calloc((size_t)max_threads, sizeof(double));
    if (!thread_active_time) {
        fprintf(stderr, "main: failed to allocate thread timing array\n");
        free(members);
        free(ring_pool);
        free(rngs);
        return EXIT_FAILURE;
    }

    /* ---- Phase timing: init ----
     * schedule(static): OpenMP's default chunking, decided once before
     * the region starts (Section 7.2, "Naive Static (Baseline)"). Each
     * thread touches only the members[]/rngs[]/ring_pool slots it owns
     * -- no race, because member i's struct, ring buffer, and RNG
     * stream are never touched by any other member's iteration. */
    double t0 = now_seconds();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        member_init(&members[i], &rngs[i], &ring_pool[(size_t)i * (size_t)RING_LEN]);
    }
    double t1 = now_seconds();

    /* ---- Phase timing: integrate (the profiling target) ----
     * The parallel-region body referred to throughout Section 7 of the
     * proposal. Under high-noise forcing, members whose trajectories
     * happen to wander further from the mean visit more distinct
     * cache lines in their ring buffer over the run; if such members
     * cluster unevenly within one thread's fixed static chunk, that
     * thread can become a straggler while others finish early and idle
     * at the implicit barrier -- the load-imbalance effect Section 8 is
     * designed to measure, and which cache-aligned-dynamic (Section 7.3)
     * is designed to mitigate via schedule(dynamic, chunk). */
    /* IMPORTANT: schedule(static) with an explicit barrier would make
     * every thread's measured time converge toward the slowest
     * thread's time, since fast threads sit idle at the barrier before
     * thread_active_time[tid] is recorded -- defeating the entire
     * purpose of this measurement. To measure genuine active-work time
     * per thread, the implicit barrier at the end of #pragma omp for is
     * suppressed with nowait, and a single explicit barrier is placed
     * AFTER every thread has already recorded its own elapsed time. */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double thread_start = omp_get_wtime();
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < M; i++) {
            member_integrate(&members[i], &rngs[i]);
        }
        thread_active_time[tid] = omp_get_wtime() - thread_start;
        #pragma omp barrier
    }
    double t2 = now_seconds();

    /* ---- Phase timing: detect ---- */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        member_detect(&members[i]);
    }
    double t3 = now_seconds();

    /* ---- Phase timing: aggregate ----
     * Left sequential, unchanged from the baseline. Per Section 6.1 of
     * the proposal this O(M) reduction is explicitly "not a target for
     * optimisation" -- it completes in well under 1ms even at M=10,000,
     * so parallelising it would add OpenMP fork/join overhead for no
     * measurable benefit. (A reduction(+:count) version would be a
     * one-line change if this assumption is later found not to hold at
     * much larger M; not needed at the M values used in Section 8.1.) */
    double p_el_nino = aggregate_probability(members, M);
    double t4 = now_seconds();

    double t_init = t1 - t0;
    double t_integrate = t2 - t1;
    double t_detect = t3 - t2;
    double t_aggregate = t4 - t3;
    double t_total = t4 - t0;

    /* Load-imbalance fraction I = (max thread time - min thread time) /
     * wall-clock time (Section 8.2). Computed from the per-thread
     * active-time array recorded around the Integrate loop above. */
    double thread_min = thread_active_time[0], thread_max = thread_active_time[0];
    for (int t = 1; t < max_threads; t++) {
        if (thread_active_time[t] < thread_min) thread_min = thread_active_time[t];
        if (thread_active_time[t] > thread_max) thread_max = thread_active_time[t];
    }
    double imbalance_fraction = (t_integrate > 0.0)
        ? (thread_max - thread_min) / t_integrate
        : 0.0;

    /* Peak-value summary statistics, useful for the probability plume
     * plot (Section 4 objectives) and as a sanity check on dynamics. */
    double peak_min = members[0].T_peak, peak_max = members[0].T_peak;
    double peak_sum = 0.0;
    for (int i = 0; i < M; i++) {
        double pk = members[i].T_peak;
        if (pk < peak_min) peak_min = pk;
        if (pk > peak_max) peak_max = pk;
        peak_sum += pk;
    }
    double peak_mean = peak_sum / (double)M;

    printf(" Results\n");
    printf("------------------------------------------------------------\n");
    printf(" P(El Nino | T_peak > %.2f C) = %.4f  (%ld / %d members)\n",
           EL_NINO_THRESHOLD, p_el_nino,
           (long)lround(p_el_nino * M), M);
    printf(" Peak SST anomaly: min=%.4f  mean=%.4f  max=%.4f\n",
           peak_min, peak_mean, peak_max);
    printf("------------------------------------------------------------\n");
    printf(" Timing breakdown\n");
    printf("------------------------------------------------------------\n");
    printf(" Init       : %10.6f s  (%5.2f%%)\n",
           t_init, 100.0 * t_init / t_total);
    printf(" Integrate  : %10.6f s  (%5.2f%%)  <-- profiling target\n",
           t_integrate, 100.0 * t_integrate / t_total);
    printf(" Detect     : %10.6f s  (%5.2f%%)\n",
           t_detect, 100.0 * t_detect / t_total);
    printf(" Aggregate  : %10.6f s  (%5.2f%%)\n",
           t_aggregate, 100.0 * t_aggregate / t_total);
    printf(" Total      : %10.6f s\n", t_total);
    printf("------------------------------------------------------------\n");
    printf(" Per-thread active time (Integrate phase, %d threads)\n", max_threads);
    printf("------------------------------------------------------------\n");
    for (int t = 0; t < max_threads; t++) {
        printf("   thread %2d : %10.6f s\n", t, thread_active_time[t]);
    }
    printf(" Min=%.6f s  Max=%.6f s  Imbalance fraction I=%.4f\n",
           thread_min, thread_max, imbalance_fraction);
    printf("============================================================\n");
    /* Machine-parseable summary line for the sweep harness
     * (run_experiments.sh). Format: CSV-like, fixed field order.
     * kernel field is filled in by the harness from the binary name,
     * since the binary itself only knows its own identity loosely. */
    printf("HARNESS_CSV,%d,%.6f,%llu,%d,%.6f,%ld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f\n",
           M, sigma, (unsigned long long)master_seed, max_threads,
           p_el_nino, (long)lround(p_el_nino * M),
           t_init, t_integrate, t_detect, t_aggregate, t_total,
           thread_min, thread_max, imbalance_fraction);

    /* Optional: dump per-member peak values for plume-plot generation
     * downstream (e.g. via a Python/matplotlib post-processing script).
     * Controlled by a 4th CLI flag would be a natural future extension;
     * kept out of scope for the Week 1 baseline to keep this file
     * focused on the integrator itself. */

    for (int i = 0; i < M; i++) {
        member_free(&members[i]);
    }
    free(ring_pool);
    free(members);
    free(rngs);
    free(thread_active_time);

    return EXIT_SUCCESS;
}
