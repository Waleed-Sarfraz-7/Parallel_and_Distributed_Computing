/* ============================================================================
 * enso_cache_aligned_dynamic.c
 *
 * Cache-Aligned Dynamic OpenMP Monte Carlo ensemble simulator for the
 * stochastic Delayed Oscillator model of ENSO (Battisti & Hirst, 1989).
 *
 * This is the SECOND of three parallel configurations defined in Section 7
 * of the project proposal ("Cache-Aligned Dynamic (Primary Treatment)",
 * Section 7.3). It is a deliberately minimal diff from
 * enso_naive_static.c -- exactly three changes are made, each targeting
 * one of the two bottlenecks identified in Section 2.3 of the proposal:
 *
 *   (1) member_t is padded to a full 64-byte cache line with alignas(64),
 *       and the member array is allocated with aligned_alloc(64, ...)
 *       rather than plain malloc(). Unpadded, member_t is 40 bytes --
 *       1.6 members fit per cache line, so under naive-static roughly
 *       every other cache line in members[] straddles two different
 *       members, both of which write T / T_peak / ring_pos on every one
 *       of the 1,800 integration steps. Padding to 64 bytes guarantees
 *       no two members ever share a cache line, eliminating this
 *       coherence-protocol traffic at the source.
 *
 *   (2) rng_state_t is likewise padded to 64 bytes and the rngs[] array
 *       aligned_alloc'd. Unpadded, rng_state_t is 32 bytes -- exactly 2
 *       states per cache line -- and every Gaussian draw mutates s[0],
 *       s[1], has_spare and spare, so this is an equally real
 *       false-sharing site, not a hypothetical one. (This is the CPU
 *       analogue of the proposal's "warp-aligned cuRAND state layout"
 *       mechanism in the original GPU design: in both cases, the fix is
 *       guaranteeing that no two execution units' independent RNG state
 *       physically overlaps in the same coherence/memory-transaction
 *       unit.)
 *
 *   (3) schedule(static) is replaced with schedule(dynamic, chunk) on
 *       the Integrate loop specifically (the >90% profiling target).
 *       Idle threads pull a new small chunk of members as soon as they
 *       finish their current one, instead of being locked into a fixed
 *       block decided before the region starts -- this is what lets the
 *       configuration recover from the case where noisy, slow-to-settle
 *       members happen to land disproportionately in one thread's
 *       static chunk.
 *
 * Everything else -- the model, the Euler-Maruyama integrator, the
 * GZT-style ring-buffer history handling, the per-member seeding
 * strategy, the Init/Detect/Aggregate phase structure -- is BYTE-FOR-
 * BYTE identical to enso_naive_static.c. This is intentional: the only
 * way the false-sharing/scheduling comparison in Section 8 of the
 * proposal is meaningful is if naive-static and cache-aligned-dynamic
 * differ in exactly these three respects and nothing else.
 *
 * Numerical method (unchanged from the sequential baseline):
 *   - Integration scheme : Euler-Maruyama (Higham, 2001).
 *   - Delay-term handling : fixed-size history ring buffer, following
 *     Ghil, Zaliapin & Thompson (2008), arXiv:0712.1312.
 *
 * Model:
 *   dT/dt = a*T(t) - b*T(t - tau) + sigma*xi(t)
 *
 * Correctness requirement (Section 3 of the proposal): the probability
 * output of this file must match enso_sequential.c and
 * enso_naive_static.c to within 1% statistical tolerance at the same
 * (M, sigma, seed) -- and at the same seed, with a fixed RNG-to-member
 * assignment that does not depend on scheduling, it should match
 * EXACTLY, the same way naive-static matched the sequential baseline
 * exactly. Padding and scheduling policy change WHEN work happens and
 * WHERE it lives in memory, never WHAT is computed.
 *
 * Build:
 *   gcc -O2 -fopenmp -Wall -Wextra -std=c11 -o enso_cache_aligned_dynamic \
 *       enso_cache_aligned_dynamic.c -lm
 *
 * Usage:
 *   ./enso_cache_aligned_dynamic [M] [sigma] [seed] [num_threads] [chunk]
 *     M           : ensemble size              (default 10000)
 *     sigma       : wind-burst noise amplitude  (default 0.20)
 *     seed        : PRNG seed                   (default 42)
 *     num_threads : OpenMP thread count          (default: OMP_NUM_THREADS
 *                   env var, or all available cores if unset)
 *     chunk       : dynamic schedule chunk size  (default 8; see Section
 *                   8.1 of the proposal, "Dynamic chunk size" sweep)
 * ==========================================================================*/

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdalign.h>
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
static int RING_LEN;       /* LOGICAL ring length = tau / DT (delay-buffer
                               size; used in all modulo arithmetic --
                               this is a physical model constant and is
                               IDENTICAL to the sequential/naive-static
                               kernels, never changed for alignment) */
static int RING_STRIDE;    /* PHYSICAL per-member stride in the pool, in
                               doubles, rounded up from RING_LEN to the
                               next multiple of 8 doubles (64 bytes / 8
                               bytes-per-double). This is purely a
                               storage-layout choice -- it guarantees
                               consecutive members' ring buffers each
                               start on a fresh cache line and never
                               straddle one. RING_STRIDE >= RING_LEN
                               always; the [RING_LEN, RING_STRIDE) tail
                               of each member's chunk is unused padding,
                               never read or written. */

/* sigma is a runtime parameter (varies across experiment cells, see
 * Section 8.1 of the proposal), set once per program run from argv.
 * Default below matches the recalibrated high-noise value; see
 * Sequential Algorithm Writeup, Section 3. */
static double PARAM_SIGMA_RUNTIME = 0.20;

/* ---------------------------------------------------------------------
 * Per-member PRNG state, cache-line padded.
 *
 * Unpadded this struct is 32 bytes (2 fit per 64-byte cache line). Every
 * Gaussian draw mutates s[0], s[1], has_spare and spare, so two members
 * whose rng_state_t structs share a cache line generate genuine
 * coherence-protocol traffic every single timestep under multi-core
 * execution, despite being logically fully independent streams.
 * alignas(64) plus explicit tail padding guarantees each instance
 * occupies a whole 64-byte cache line by itself. The padding size is
 * checked with a _Static_assert immediately below the struct, so a
 * layout mismatch on a different compiler/platform fails the build
 * rather than silently reintroducing false sharing.
 *
 * We use a small, fast, well-tested generator (xorshift128+) rather
 * than libc rand(), since rand() has well-documented poor statistical
 * quality and is not thread-safe.
 * ------------------------------------------------------------------- */
typedef struct {
    alignas(64) uint64_t s[2];
    int has_spare;
    double spare;
    char _pad[32]; /* pads struct out to 64 bytes total; verified at runtime */
} rng_state_t;

_Static_assert(sizeof(rng_state_t) == 64,
    "rng_state_t must be exactly one 64-byte cache line; adjust _pad[] "
    "if this fails on a platform with different struct layout/alignment.");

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
/* ---------------------------------------------------------------------
 * Per-member state, cache-line padded.
 *
 * Unpadded this struct is 40 bytes (1.6 fit per 64-byte cache line) --
 * meaning roughly every other cache line in a tightly packed members[]
 * array straddles two different members. T, T_peak, and ring_pos are
 * all rewritten on every one of the integration loop's 1,800 timesteps
 * (Section 6.1), so this is the single largest false-sharing site in
 * the naive-static kernel under genuine multi-core execution. alignas(64)
 * plus explicit tail padding guarantees one cache line per member.
 * ------------------------------------------------------------------- */
typedef struct {
    alignas(64) double *ring;  /* points into the shared, also-aligned pool */
    int     ring_pos;   /* current write position in the ring          */
    double  T;          /* current SST anomaly                          */
    double  T_peak;      /* running peak SST anomaly                     */
    int     el_nino;     /* 1 if T_peak ever exceeded threshold          */
    char    _pad[28];   /* pads struct out to 64 bytes total; verified at compile time */
} member_t;

_Static_assert(sizeof(member_t) == 64,
    "member_t must be exactly one 64-byte cache line; adjust _pad[] if "
    "this fails on a platform with different struct layout/alignment.");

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
    int chunk_size = 8;  /* Section 8.1 default; sweep candidates: 1/8/32 */

    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) sigma = atof(argv[2]);
    if (argc > 3) master_seed = (uint64_t)strtoull(argv[3], NULL, 10);
    if (argc > 4) num_threads = atoi(argv[4]);
    if (argc > 5) chunk_size = atoi(argv[5]);

    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
    if (chunk_size < 1) chunk_size = 1;

    if (M <= 0) {
        fprintf(stderr, "M must be positive\n");
        return EXIT_FAILURE;
    }

    PARAM_SIGMA_RUNTIME = sigma;
    S_STEPS = (int)lround((FORECAST_YEARS) / DT);
    double tau_years = PARAM_TAU_MONTHS / MONTHS_PER_YEAR;
    RING_LEN = (int)lround(tau_years / DT);
    if (RING_LEN < 1) RING_LEN = 1;
    /* Round RING_LEN up to the next multiple of 8 doubles (= 64 bytes)
     * so each member's physical ring chunk in the pool is a whole
     * number of cache lines, and consecutive members' chunks never
     * straddle a line boundary. The extra [RING_LEN, RING_STRIDE)
     * slots per member are allocated but never read or written --
     * RING_LEN (the logical delay length used in all ring_pos modulo
     * arithmetic) is completely unchanged from the sequential and
     * naive-static kernels. */
    RING_STRIDE = ((RING_LEN + 7) / 8) * 8;

    printf("============================================================\n");
    printf(" Cache-Aligned Dynamic OpenMP ENSO Ensemble (Euler-Maruyama)\n");
    printf("============================================================\n");
    printf(" Ensemble size M        : %d\n", M);
    printf(" Noise amplitude sigma  : %.3f\n", sigma);
    printf(" Timestep dt (years)    : %.4f\n", DT);
    printf(" Forecast horizon       : %.2f year(s), %d steps/member\n",
           FORECAST_YEARS, S_STEPS);
    printf(" Delay tau              : %.1f months (%d logical ring slots, "
           "%d physical/cache-aligned)\n",
           PARAM_TAU_MONTHS, RING_LEN, RING_STRIDE);
    printf(" Master seed             : %llu\n",
           (unsigned long long)master_seed);
    printf(" OpenMP threads          : %d (schedule(dynamic, %d))\n",
           omp_get_max_threads(), chunk_size);
    printf(" sizeof(member_t)        : %zu bytes (1 cache line)\n",
           sizeof(member_t));
    printf(" sizeof(rng_state_t)     : %zu bytes (1 cache line)\n",
           sizeof(rng_state_t));
    printf("------------------------------------------------------------\n");

    /* aligned_alloc requires size to be an exact multiple of alignment.
     * sizeof(member_t) and sizeof(rng_state_t) are each exactly 64
     * (enforced by the _Static_assert checks above), so M*sizeof(...)
     * is automatically a multiple of 64 for any M. */
    member_t *members = (member_t *)aligned_alloc(64, sizeof(member_t) * (size_t)M);
    if (!members) {
        fprintf(stderr, "main: failed to allocate member array\n");
        return EXIT_FAILURE;
    }

    /* Single contiguous, 64-byte-aligned pool for all ring buffers.
     * Each member occupies RING_STRIDE doubles (a whole number of
     * cache lines; see RING_STRIDE computation above) rather than the
     * naive-static kernel's tightly packed RING_LEN doubles -- this is
     * the change that removes ring-buffer false sharing between
     * adjacent members. sizeof(double)*RING_STRIDE is itself a
     * multiple of 64 by construction (RING_STRIDE is a multiple of 8),
     * so the total allocation size is too, satisfying aligned_alloc's
     * requirement. */
    double *ring_pool = (double *)aligned_alloc(
        64, sizeof(double) * (size_t)M * (size_t)RING_STRIDE);
    if (!ring_pool) {
        fprintf(stderr, "main: failed to allocate ring buffer pool\n");
        free(members);
        return EXIT_FAILURE;
    }

    /* One PRNG stream per member, independently seeded from the master
     * seed via splitmix64 (seeding strategy and order unchanged from
     * naive-static). Cache-line-padded and 64-byte-aligned, eliminating
     * RNG-state false sharing -- see rng_state_t definition above. */
    rng_state_t *rngs = (rng_state_t *)aligned_alloc(64, sizeof(rng_state_t) * (size_t)M);
    if (!rngs) {
        fprintf(stderr, "main: failed to allocate RNG array\n");
        free(members);
        free(ring_pool);
        return EXIT_FAILURE;
    }

    /* This seed-derivation loop is DELIBERATELY left sequential (not
     * parallelised), exactly as in naive-static: splitmix64's internal counter must advance in a fixed,
     * deterministic order for member i's seed to be reproducible
     * regardless of how many threads later process that member, or
     * which thread does so, or which scheduling policy is in effect.
     * This guarantee is what makes the naive-static vs cache-aligned-
     * dynamic comparison in Section 8 valid in the first place: both
     * kernels assign IDENTICAL seeds to IDENTICAL member indices, so
     * any difference in output beyond floating-point summation order
     * reflects a real bug, not a seeding artefact. */
    {
        uint64_t seed_stream = master_seed;
        for (int i = 0; i < M; i++) {
            uint64_t member_seed = splitmix64(&seed_stream);
            rng_seed(&rngs[i], member_seed);
        }
    }

    /* Per-thread active-time accumulator, same purpose and mechanism as
     * naive-static -- see that file for the full nowait/barrier
     * rationale. The comparison this enables (naive-static's I vs this
     * kernel's I, both from the SAME instrumentation) is the direct
     * empirical test of Section 8.3's "thread load-imbalance fraction
     * at least 30% lower under dynamic scheduling" prediction. */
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
     * schedule(dynamic, chunk_size): unlike naive-static's fixed
     * up-front chunking, threads here pull a new chunk of chunk_size
     * members as soon as they finish their current one. Applied to
     * Init too (not just Integrate) purely for consistency -- Init's
     * cost is uniform across members regardless of noise level, so
     * scheduling policy should not matter here and Section 8's
     * experiments do not depend on it; Integrate is where it matters. */
    double t0 = now_seconds();
    #pragma omp parallel for schedule(dynamic, chunk_size)
    for (int i = 0; i < M; i++) {
        member_init(&members[i], &rngs[i], &ring_pool[(size_t)i * (size_t)RING_STRIDE]);
    }
    double t1 = now_seconds();

    /* ---- Phase timing: integrate (THE primary-treatment mechanism) ----
     * This is the parallel-region body referred to throughout Section 7
     * of the proposal, and the one place where schedule(dynamic,
     * chunk_size) is doing real work for this kernel. Under naive-
     * static's fixed up-front chunking, a thread whose chunk happens to
     * contain disproportionately many noisy/high-excursion members
     * becomes a straggler, while other threads idle at the implicit
     * barrier once their own chunk finishes. Under dynamic scheduling,
     * idle threads immediately pull a fresh chunk_size-member chunk
     * instead of waiting, so the imbalance is bounded by chunk_size
     * rather than by the worst possible static partition -- this is the
     * exact mechanism Section 8's load-imbalance-fraction metric is
     * designed to detect a reduction in.
     *
     * nowait + explicit barrier: same reasoning as naive-static -- the
     * implicit barrier at the end of #pragma omp for would make every
     * thread's measured active time converge toward the slowest
     * thread's time, hiding exactly the imbalance reduction this
     * configuration is supposed to demonstrate. */
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double thread_start = omp_get_wtime();
        #pragma omp for schedule(dynamic, chunk_size) nowait
        for (int i = 0; i < M; i++) {
            member_integrate(&members[i], &rngs[i]);
        }
        thread_active_time[tid] = omp_get_wtime() - thread_start;
        #pragma omp barrier
    }
    double t2 = now_seconds();

    /* ---- Phase timing: detect ---- */
    #pragma omp parallel for schedule(dynamic, chunk_size)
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
     * wall-clock time (Section 8.2), same computation as naive-static
     * -- this is what makes the two numbers directly comparable. */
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
    printf("HARNESS_CSV,%d,%.6f,%llu,%d,%.6f,%ld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f\n",
           M, sigma, (unsigned long long)master_seed, max_threads,
           p_el_nino, (long)lround(p_el_nino * M),
           t_init, t_integrate, t_detect, t_aggregate, t_total,
           thread_min, thread_max, imbalance_fraction);

    for (int i = 0; i < M; i++) {
        member_free(&members[i]);
    }
    free(ring_pool);
    free(members);
    free(rngs);
    free(thread_active_time);

    return EXIT_SUCCESS;
}
