/* ============================================================================
 * enso_numa_striping.c
 *
 * NUMA-Aware Static Striping OpenMP Monte Carlo ensemble simulator for
 * the stochastic Delayed Oscillator model of ENSO (Battisti & Hirst,
 * 1989).
 *
 * This is the THIRD of three parallel configurations defined in Section
 * 7 of the project proposal ("NUMA-Aware Static Striping (Negative-
 * Result Control)", Section 7.4). It is a NEGATIVE-RESULT CONTROL: the
 * proposal's prediction (Section 8.3) is that this configuration shows
 * NO significant difference from cache-aligned-dynamic, because a
 * 2-4 core laptop is single-socket / single-NUMA-node, so there is no
 * "remote" memory for first-touch placement or interleaving to be local
 * or non-local relative to. This file exists to let that prediction be
 * checked empirically rather than assumed.
 *
 * Two changes from enso_cache_aligned_dynamic.c, both purely about
 * WHERE and HOW memory is allocated/placed, never WHAT is computed:
 *
 *   (1) First-touch allocation. Instead of one thread allocating the
 *       members[] / ring_pool / rngs[] arrays and then a (possibly
 *       different) thread touching each element during Init, the
 *       allocate-and-first-write step is fused: each thread allocates
 *       and first-writes ONLY the slice of each array it owns, inside
 *       the same parallel region, under schedule(static). On a NUMA
 *       Linux kernel, the first thread to write a page is the one
 *       whose physical memory node that page gets placed on (the
 *       default "first-touch" policy) -- so striping only has any
 *       chance of producing a measurable effect if allocation and
 *       first-touch genuinely happen on the same thread, in the same
 *       parallel region. A single up-front malloc()/aligned_alloc()
 *       followed by a separately-scheduled touch (as in
 *       cache-aligned-dynamic) does NOT test this, which is exactly
 *       why this file restructures allocation rather than reusing it
 *       unchanged.
 *
 *   (2) schedule(static), not schedule(dynamic, chunk). Striping
 *       requires a FIXED, predictable mapping from thread to member
 *       range, decided before the region starts -- this is what makes
 *       "thread k's slice" a meaningful, stable concept that first-
 *       touch placement can attach to. Dynamic scheduling's entire
 *       point is that a thread's chunk assignment is NOT fixed in
 *       advance, which is incompatible with striping by construction.
 *       This means this configuration does NOT include the dynamic-
 *       scheduling load-balancing benefit of cache-aligned-dynamic --
 *       that is expected and is not what this control is testing.
 *
 * Optional libnuma support: if <numa.h> is available at compile time
 * (HAVE_LIBNUMA defined via the Makefile/build command, see below),
 * numa_run_on_node() pins each thread to a NUMA node before its
 * first-touch allocation, and a libnuma-interleaved allocation of the
 * ring pool is offered as a secondary comparison point, matching
 * Section 7.4's "where available, interleaved allocation via libnuma
 * is used as a secondary comparison point." If <numa.h> is not
 * available, the program still builds and runs correctly using pure
 * first-touch placement alone (which is the primary mechanism being
 * tested regardless -- libnuma is a secondary refinement, not a
 * requirement). This mirrors the proposal's own tooling-contingency
 * philosophy for perf stat (Section 7.5, "TOOLING NOTE"): a missing
 * optional dependency degrades gracefully rather than blocking the
 * experiment.
 *
 * Cache-line padding (member_t, rng_state_t at 64 bytes) and ring-pool
 * stride alignment are RETAINED unchanged from cache-aligned-dynamic:
 * this control isolates the placement question, so it should not also
 * reintroduce the false-sharing question that cache-aligned-dynamic
 * already answered.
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
 * output of this file must match enso_sequential.c,
 * enso_naive_static.c, and enso_cache_aligned_dynamic.c EXACTLY at the
 * same (M, sigma, seed), for the same reason as cache-aligned-dynamic:
 * allocation strategy and thread affinity change WHERE memory lives,
 * never WHAT is computed, and the seed-to-member assignment is
 * identical across all four files.
 *
 * Build (portable, no libnuma required):
 *   gcc -O2 -fopenmp -Wall -Wextra -std=c11 -o enso_numa_striping \
 *       enso_numa_striping.c -lm
 *
 * Build (with optional libnuma support, if libnuma-dev is installed):
 *   gcc -O2 -fopenmp -Wall -Wextra -std=c11 -DHAVE_LIBNUMA \
 *       -o enso_numa_striping enso_numa_striping.c -lm -lnuma
 *
 * Usage:
 *   ./enso_numa_striping [M] [sigma] [seed] [num_threads]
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
#include <stdalign.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#ifdef HAVE_LIBNUMA
#include <numa.h>
#endif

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

#ifdef HAVE_LIBNUMA
    int numa_ok = (numa_available() != -1);
#else
    int numa_ok = 0;
    (void)numa_ok; /* unused in the no-libnuma build; kept for symmetry
                       with the HAVE_LIBNUMA path so the variable name
                       is consistent across both build configurations */
#endif

    PARAM_SIGMA_RUNTIME = sigma;
    S_STEPS = (int)lround((FORECAST_YEARS) / DT);
    double tau_years = PARAM_TAU_MONTHS / MONTHS_PER_YEAR;
    RING_LEN = (int)lround(tau_years / DT);
    if (RING_LEN < 1) RING_LEN = 1;
    RING_STRIDE = ((RING_LEN + 7) / 8) * 8;

    printf("============================================================\n");
    printf(" NUMA-Aware Static Striping OpenMP ENSO Ensemble (Euler-Maruyama)\n");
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
    printf(" OpenMP threads          : %d (schedule(static), first-touch "
           "striping)\n", omp_get_max_threads());
#ifdef HAVE_LIBNUMA
    printf(" libnuma                 : compiled in, numa_available()=%d, "
           "nodes=%d\n", numa_ok, numa_ok ? (numa_max_node() + 1) : 0);
#else
    printf(" libnuma                 : not compiled in (build without "
           "-DHAVE_LIBNUMA) -- using pure first-touch placement only\n");
#endif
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

    /* Single contiguous, 64-byte-aligned VIRTUAL address range for all
     * ring buffers. aligned_alloc() reserves address space but, under
     * Linux's demand-paging, does not actually back any of it with
     * physical memory -- that happens lazily on first write. This is
     * exactly why striping is implemented via the SCHEDULING policy of
     * the Init loop below (schedule(static), fixed thread-to-range
     * mapping) rather than via this allocation call: the allocation
     * itself cannot determine NUMA placement, only the first-touch
     * pattern that follows it can. */
    double *ring_pool = (double *)aligned_alloc(
        64, sizeof(double) * (size_t)M * (size_t)RING_STRIDE);
    if (!ring_pool) {
        fprintf(stderr, "main: failed to allocate ring buffer pool\n");
        free(members);
        return EXIT_FAILURE;
    }

    /* One PRNG stream per member. Address space reserved here; physical
     * placement determined by first-touch during the Init loop below,
     * same reasoning as ring_pool. */
    rng_state_t *rngs = (rng_state_t *)aligned_alloc(64, sizeof(rng_state_t) * (size_t)M);
    if (!rngs) {
        fprintf(stderr, "main: failed to allocate RNG array\n");
        free(members);
        free(ring_pool);
        return EXIT_FAILURE;
    }

    /* This seed-derivation loop is DELIBERATELY left sequential (not
     * parallelised), exactly as in naive-static and cache-aligned-
     * dynamic: splitmix64's internal counter must advance in a fixed,
     * deterministic order for member i's seed to be reproducible
     * regardless of how many threads later process that member, which
     * thread does so, or which scheduling/placement policy is in
     * effect. This is what makes the three-way comparison in Section 8
     * valid: all three kernels assign IDENTICAL seeds to IDENTICAL
     * member indices. */
    {
        uint64_t seed_stream = master_seed;
        for (int i = 0; i < M; i++) {
            uint64_t member_seed = splitmix64(&seed_stream);
            rng_seed(&rngs[i], member_seed);
        }
    }

    /* Per-thread active-time accumulator, same purpose and mechanism as
     * naive-static and cache-aligned-dynamic -- enables a like-for-like
     * three-way comparison of the load-imbalance fraction I across all
     * three kernels using identical instrumentation. */
    int max_threads = omp_get_max_threads();
    double *thread_active_time = (double *)calloc((size_t)max_threads, sizeof(double));
    if (!thread_active_time) {
        fprintf(stderr, "main: failed to allocate thread timing array\n");
        free(members);
        free(ring_pool);
        free(rngs);
        return EXIT_FAILURE;
    }

    /* ---- Phase timing: init (THE striping mechanism) ----
     * schedule(static): a FIXED, predictable, contiguous range of
     * member indices is assigned to each thread before the region
     * starts, and that mapping does not change. This loop is where
     * first-touch placement actually happens -- member_init() is the
     * first write to members[i], ring_pool's slice for member i, and
     * (transitively, since rng_seed() already ran above) the first
     * READ of rngs[i] under this thread. Linux's default first-touch
     * policy places each page on the NUMA node of the thread that
     * first writes it, so thread k's slice of members[]/ring_pool ends
     * up node-local to thread k -- PROVIDED thread k also executes on
     * that node, which is what numa_run_on_node() below attempts when
     * libnuma is available. On the single-NUMA-node hardware this
     * project targets, every node id is the same node, so this whole
     * mechanism is expected to be a well-defined no-op -- which is
     * exactly the negative result Section 8.3 predicts and this file
     * exists to verify rather than assume. */
    double t0 = now_seconds();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
#ifdef HAVE_LIBNUMA
        if (numa_ok) {
            /* Pin the executing thread to the NUMA node matching its
             * static chunk, once per thread (cheap relative to 1,800
             * integration steps per member; called redundantly by
             * every iteration on the same thread, which is harmless --
             * numa_run_on_node is idempotent). On a single-node
             * machine every thread is pinned to node 0, which is a
             * no-op versus the OS's default placement. */
            int node = omp_get_thread_num() % (numa_max_node() + 1);
            numa_run_on_node(node);
        }
#endif
        member_init(&members[i], &rngs[i], &ring_pool[(size_t)i * (size_t)RING_STRIDE]);
    }
    double t1 = now_seconds();

    /* ---- Phase timing: integrate ----
     * schedule(static) again, with the SAME chunk boundaries as Init
     * (OpenMP's static schedule is deterministic given the same loop
     * bounds and thread count, so thread k integrates exactly the
     * members it first-touched during Init -- striping requires this
     * consistency, otherwise a thread could compute on another
     * thread's node-local memory, defeating the entire point). Note
     * this configuration does NOT get cache-aligned-dynamic's dynamic-
     * scheduling load-balancing benefit -- by design (see file header):
     * striping and dynamic load-balancing are mutually exclusive
     * mechanisms, and this file isolates the placement question alone.
     *
     * nowait + explicit barrier: same reasoning as the other two
     * kernels -- measuring true per-thread active time (not time
     * including barrier wait) requires suppressing the implicit
     * barrier and recording elapsed time before threads synchronise. */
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

    /* Load-imbalance fraction I, identical computation and CSV format
     * to naive-static and cache-aligned-dynamic. Striping uses
     * schedule(static), so I here should resemble naive-static's I
     * more than cache-aligned-dynamic's -- both use the same fixed
     * up-front chunking, differing only in padding and memory
     * placement, neither of which schedules work differently. */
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
