/* Machine limits for the roofline: memory bandwidth and FP64 peak.
 * Independent of the Y=AX code and of external libraries. Threads, places and
 * binding come from the OpenMP environment (OMP_NUM_THREADS, OMP_PLACES,
 * OMP_PROC_BIND). Every thread reports the CPU and NUMA node it runs on, and
 * a sample of the pages of its own buffers is located with move_pages(2).
 *
 *   read    SIZE_MiB REPS [parallel|master]  sum of one array, read only
 *   triad   SIZE_MiB REPS [parallel|master]  a = b + s*c, three arrays of SIZE_MiB
 *   peak256 ITERS REPS                       12 independent 256-bit FMA chains/thread
 *   peak512 ITERS REPS                       same with 512-bit FMA (AVX-512 builds)
 *
 * SIZE_MiB is the total size of one array, split in equal private buffers, one
 * per thread. "parallel" (default): each thread allocates and first-touches its
 * own buffers, so their pages land on its NUMA node; "master": thread 0 does it
 * for all threads. Bytes follow the STREAM convention: read 8 B per element,
 * triad 24 B per element (the write-allocate read of a is not counted).
 * A repetition is timed by thread 0 from a barrier to the barrier after the
 * slowest thread; one untimed repetition comes first. Every repetition is
 * checked: exact sums for read, a == 7 everywhere for triad, the analytic fixed
 * point for the FMA chains.
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MAX_THREADS 256
#define PAGE_SAMPLES 64
#define BLOCK 16
#define CHAINS 12
#define ALIGNMENT ((size_t)2 << 20)

typedef struct {
    double *a, *b, *c;
    size_t n;
    int cpu, node, sampled, on_node, unknown, failed;
    double sink;
} worker;

static long parse_positive(const char *text, long max) {
    if (!text || !*text) return -1;
    for (const char *p = text; *p; ++p) if (*p < '0' || *p > '9') return -1;
    char *end = NULL;
    long value = strtol(text, &end, 10);
    return (*end || value < 1 || value > max) ? -1 : value;
}

static double *alloc_array(size_t n) {
    size_t bytes = n * sizeof(double);
    bytes = (bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    return aligned_alloc(ALIGNMENT, bytes ? bytes : ALIGNMENT);
}

/* Node of up to PAGE_SAMPLES evenly spaced pages of x[0..n): counts pages on
 * `node`, pages elsewhere and pages whose node is unknown. */
static void locate(const double *x, size_t n, int node, worker *w) {
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t first = ((uintptr_t)x + page - 1) / page * page;
    const uintptr_t last = ((uintptr_t)(x + n)) / page * page;
    if (last <= first) return;
    size_t pages = (size_t)((last - first) / page), count = pages < PAGE_SAMPLES ? pages : PAGE_SAMPLES;
    void *where[PAGE_SAMPLES];
    int status[PAGE_SAMPLES];
    for (size_t s = 0; s < count; ++s)
        where[s] = (void *)(first + (count > 1 ? s * (pages - 1) / (count - 1) : 0) * page);
    long rc = syscall(SYS_move_pages, 0, (unsigned long)count, where, NULL, status, 0);
    for (size_t s = 0; s < count; ++s) {
        w->sampled++;
        if (rc != 0 || status[s] < 0) w->unknown++;
        else if (status[s] == node) w->on_node++;
    }
}

static double sum_array(const double *restrict x, size_t n) {
    double acc[BLOCK] = {0};
    for (size_t i = 0; i < n; i += BLOCK) {
        #pragma omp simd
        for (int j = 0; j < BLOCK; ++j) acc[j] += x[i + j];
    }
    double s = 0.0;
    for (int j = 0; j < BLOCK; ++j) s += acc[j];
    return s;
}

static void triad(double *restrict a, const double *restrict b, const double *restrict c,
                  double s, size_t n) {
    for (size_t i = 0; i < n; ++i) a[i] = b[i] + s * c[i];
}

/* acc = acc*B + C converges to C/(1-B) = 1 without overflow or subnormals. */
#define FMA_B 0.999999
#define FMA_C 1e-6

#if defined(__AVX2__) && defined(__FMA__)
static double peak256(long iters) {
    const __m256d b = _mm256_set1_pd(FMA_B), c = _mm256_set1_pd(FMA_C);
    __m256d r[CHAINS];
    for (int q = 0; q < CHAINS; ++q) r[q] = _mm256_setzero_pd();
    for (long i = 0; i < iters; ++i) {
        r[0] = _mm256_fmadd_pd(r[0], b, c);   r[1] = _mm256_fmadd_pd(r[1], b, c);
        r[2] = _mm256_fmadd_pd(r[2], b, c);   r[3] = _mm256_fmadd_pd(r[3], b, c);
        r[4] = _mm256_fmadd_pd(r[4], b, c);   r[5] = _mm256_fmadd_pd(r[5], b, c);
        r[6] = _mm256_fmadd_pd(r[6], b, c);   r[7] = _mm256_fmadd_pd(r[7], b, c);
        r[8] = _mm256_fmadd_pd(r[8], b, c);   r[9] = _mm256_fmadd_pd(r[9], b, c);
        r[10] = _mm256_fmadd_pd(r[10], b, c); r[11] = _mm256_fmadd_pd(r[11], b, c);
    }
    double lanes[4], s = 0.0;
    for (int q = 0; q < CHAINS; ++q) {
        _mm256_storeu_pd(lanes, r[q]);
        s += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
    return s;
}
#endif

#if defined(__AVX512F__)
static double peak512(long iters) {
    const __m512d b = _mm512_set1_pd(FMA_B), c = _mm512_set1_pd(FMA_C);
    __m512d r[CHAINS];
    for (int q = 0; q < CHAINS; ++q) r[q] = _mm512_setzero_pd();
    for (long i = 0; i < iters; ++i) {
        r[0] = _mm512_fmadd_pd(r[0], b, c);   r[1] = _mm512_fmadd_pd(r[1], b, c);
        r[2] = _mm512_fmadd_pd(r[2], b, c);   r[3] = _mm512_fmadd_pd(r[3], b, c);
        r[4] = _mm512_fmadd_pd(r[4], b, c);   r[5] = _mm512_fmadd_pd(r[5], b, c);
        r[6] = _mm512_fmadd_pd(r[6], b, c);   r[7] = _mm512_fmadd_pd(r[7], b, c);
        r[8] = _mm512_fmadd_pd(r[8], b, c);   r[9] = _mm512_fmadd_pd(r[9], b, c);
        r[10] = _mm512_fmadd_pd(r[10], b, c); r[11] = _mm512_fmadd_pd(r[11], b, c);
    }
    double lanes[8], s = 0.0;
    for (int q = 0; q < CHAINS; ++q) {
        _mm512_storeu_pd(lanes, r[q]);
        for (int l = 0; l < 8; ++l) s += lanes[l];
    }
    return s;
}
#endif

static int compare_double(const void *p, const void *q) {
    const double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

static const char *bind_name(omp_proc_bind_t bind) {
    switch (bind) {
        case omp_proc_bind_false: return "false";
        case omp_proc_bind_true: return "true";
        case omp_proc_bind_master: return "master";
        case omp_proc_bind_close: return "close";
        case omp_proc_bind_spread: return "spread";
        default: return "unknown";
    }
}

static int usage(const char *argv0) {
    fprintf(stderr, "CP_ERROR: Usage: %s read|triad SIZE_MiB REPS [parallel|master] | "
                    "peak256|peak512 ITERS REPS\n", argv0);
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 5) return usage(argv[0]);
    const char *test = argv[1];
    const int is_read = !strcmp(test, "read"), is_triad = !strcmp(test, "triad");
    const int is_p256 = !strcmp(test, "peak256"), is_p512 = !strcmp(test, "peak512");
    if (!is_read && !is_triad && !is_p256 && !is_p512) return usage(argv[0]);
    const long size = parse_positive(argv[2], (is_read || is_triad) ? 65536 : 2000000000L);
    const long reps = parse_positive(argv[3], 1000);
    if (size < 0 || reps < 0) return usage(argv[0]);
    int master_init = 0;
    if (argc == 5) {
        if (!(is_read || is_triad)) return usage(argv[0]);
        if (!strcmp(argv[4], "master")) master_init = 1;
        else if (strcmp(argv[4], "parallel")) return usage(argv[0]);
    }
#if !(defined(__AVX2__) && defined(__FMA__))
    if (is_p256) { fprintf(stderr, "CP_ERROR: peak256 needs a build with AVX2 and FMA\n"); return 2; }
#endif
#if !defined(__AVX512F__)
    if (is_p512) { fprintf(stderr, "CP_ERROR: peak512 needs a build with AVX-512\n"); return 2; }
#endif
    omp_set_dynamic(0);
    const int threads = omp_get_max_threads();
    if (threads < 1 || threads > MAX_THREADS) {
        fprintf(stderr, "CP_ERROR: between 1 and %d threads supported\n", MAX_THREADS);
        return 2;
    }
    worker *w = calloc((size_t)threads, sizeof *w);
    double *times = calloc((size_t)reps, sizeof *times);
    if (!w || !times) { fprintf(stderr, "CP_ERROR: allocation failed\n"); return 2; }
    /* Equal private buffers; a multiple of BLOCK elements per thread. */
    const size_t per_thread = (is_read || is_triad)
        ? ((size_t)size << 20) / sizeof(double) / (size_t)threads / BLOCK * BLOCK : 0;
    if ((is_read || is_triad) && per_thread == 0) {
        fprintf(stderr, "CP_ERROR: SIZE_MiB too small for %d threads\n", threads);
        return 2;
    }
    int team = 0;
    double start = 0.0;

    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        worker *me = &w[t];
        #pragma omp single
        team = omp_get_num_threads();
        if (per_thread) {
            /* First touch: by each owner, or by thread 0 for every buffer. */
            for (int q = 0; q < threads; ++q) {
                if (master_init ? t != 0 : q != t) continue;
                worker *o = &w[q];
                o->n = per_thread;
                o->a = alloc_array(per_thread);
                o->b = is_triad ? alloc_array(per_thread) : NULL;
                o->c = is_triad ? alloc_array(per_thread) : NULL;
                if (!o->a || (is_triad && (!o->b || !o->c))) { o->failed = 1; continue; }
                for (size_t i = 0; i < per_thread; ++i) {
                    o->a[i] = is_triad ? 0.0 : (double)(i & 3);
                    if (is_triad) { o->b[i] = 1.0; o->c[i] = 2.0; }
                }
            }
        }
        #pragma omp barrier
        int ok = 1;
        for (int q = 0; q < threads; ++q) if (w[q].failed) ok = 0;
        for (long r = -1; ok && r < reps; ++r) {
            #pragma omp barrier
            if (t == 0) start = omp_get_wtime();
            if (is_read) {
                const double s = sum_array(me->a, me->n);
                if (s != 1.5 * (double)me->n) me->failed = 1;   /* exact: integers below 2^53 */
                me->sink += s;
            } else if (is_triad) {
                triad(me->a, me->b, me->c, 3.0, me->n);
                me->sink += me->a[me->n - 1];
            } else {
#if defined(__AVX2__) && defined(__FMA__)
                if (is_p256) me->sink += peak256(size);
#endif
#if defined(__AVX512F__)
                if (is_p512) me->sink += peak512(size);
#endif
            }
            #pragma omp barrier
            if (t == 0 && r >= 0) times[r] = omp_get_wtime() - start;
        }
        unsigned cpu = 0, node = 0;
        if (syscall(SYS_getcpu, &cpu, &node, NULL) == 0) { me->cpu = (int)cpu; me->node = (int)node; }
        else { me->cpu = -1; me->node = -1; }
        if (ok && per_thread) {
            locate(me->a, me->n, me->node, me);
            if (is_triad) {
                locate(me->b, me->n, me->node, me);
                locate(me->c, me->n, me->node, me);
                for (size_t i = 0; i < me->n; ++i) if (me->a[i] != 7.0) { me->failed = 1; break; }
            }
        }
    }

    int failed = 0, sampled = 0, on_node = 0, unknown = 0;
    for (int t = 0; t < threads; ++t) {
        failed |= w[t].failed;
        sampled += w[t].sampled; on_node += w[t].on_node; unknown += w[t].unknown;
    }
    if (team != threads) failed = 1;
    double expected_chain = 0.0;
    if (is_p256 || is_p512) {
        /* Each lane after `size` steps from 0: 1 - B^size; then times lanes and chains. */
        const double lanes = is_p256 ? 4.0 : 8.0;
        expected_chain = (1.0 - pow(FMA_B, (double)size)) * lanes * CHAINS * (double)(reps + 1);
        for (int t = 0; t < threads; ++t)
            if (!isfinite(w[t].sink) || fabs(w[t].sink - expected_chain) > 1e-6 * expected_chain) failed = 1;
    }
    qsort(times, (size_t)reps, sizeof *times, compare_double);
    const double best = times[0], median = reps % 2 ? times[reps / 2]
                                                 : 0.5 * (times[reps / 2 - 1] + times[reps / 2]);
    const double worst = times[reps - 1];
#if defined(__AVX512F__)
    const char *isa = "avx512";
#elif defined(__AVX2__) && defined(__FMA__)
    const char *isa = "avx2";
#else
    const char *isa = "generic";
#endif
    const char *places = getenv("OMP_PLACES");
    printf("MACHINE_BENCH test=%s threads=%d init=%s reps=%ld proc_bind=%s places=%s isa=%s",
           test, threads, (is_read || is_triad) ? (master_init ? "master" : "parallel") : "none",
           reps, bind_name(omp_get_proc_bind()), places ? places : "unset", isa);
    if (is_read || is_triad) {
        const double bytes = (double)per_thread * threads * sizeof(double) * (is_triad ? 3.0 : 1.0);
        printf(" array_MiB=%.3f bytes_per_rep=%.0f best_s=%.9g median_s=%.9g max_s=%.9g "
               "GBps_best=%.4f GBps_median=%.4f",
               (double)per_thread * threads * sizeof(double) / 1048576.0, bytes, best, median, worst,
               bytes / best / 1e9, bytes / median / 1e9);
        if (is_triad)
            printf(" GBps_best_with_write_allocate=%.4f", bytes * 4.0 / 3.0 / best / 1e9);
    } else {
        const double flops = (double)size * CHAINS * (is_p256 ? 8.0 : 16.0) * threads;
        printf(" iters=%ld flops_per_rep=%.0f best_s=%.9g median_s=%.9g max_s=%.9g "
               "GFLOPS_best=%.4f GFLOPS_median=%.4f GFLOPS_per_thread_best=%.4f",
               size, flops, best, median, worst, flops / best / 1e9, flops / median / 1e9,
               flops / best / 1e9 / threads);
    }
    printf(" pages_sampled=%d pages_on_thread_node=%d pages_unknown=%d check=%s cpus=",
           sampled, on_node, unknown, failed ? "FAIL" : "PASS");
    for (int t = 0; t < threads; ++t) printf("%s%d", t ? "," : "", w[t].cpu);
    printf(" nodes=");
    for (int t = 0; t < threads; ++t) printf("%s%d", t ? "," : "", w[t].node);
    printf("\n");
    for (int t = 0; t < threads; ++t) { free(w[t].a); free(w[t].b); free(w[t].c); }
    free(w); free(times);
    if (failed) fprintf(stderr, "CP_ERROR: check failed\n");
    return failed ? 1 : 0;
}
