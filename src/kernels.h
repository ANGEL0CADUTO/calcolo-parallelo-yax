#ifndef CP_KERNELS_H
#define CP_KERNELS_H
#include "common.h"

/* Local kernels computing Y = A*X on one process (A: m x n, X: n x k, Y: m x k,
 * all row-major, Y distinct from A and X). The same three operations will serve
 * every backend:
 *   prepare  preprocessing, outside the measured time; may copy and reorganize A;
 *   run      the measured product, overwriting all of Y;
 *   release  frees what prepare allocated.
 * If keeps_a is zero the caller may free A after prepare.
 *
 * Variants (report, section 6):
 *   k1, k1f  the original kernel, without and with FMA contraction;
 *   k2m, k2f register blocks, vectors along the columns of Y, A untouched;
 *   k3m, k3f register blocks, vectors along the rows of A, A in 12-row panels;
 *   g1, g2, g3 on the GPU, only in a build with CUDA (src/kernel_cuda.cu);
 *   gblas, gblasn, gblasv dgemm and dgemv of cuBLAS on the GPU, references from a library;
 *   <name>n, <name>t dgemm of a BLAS library on the CPU, only with make BLAS=<name>.
 * The suffix m uses separate multiply and add, f uses FMA.
 * k2 and k3 can also divide the columns of A into cache blocks (K4 in the
 * documents): the terms of each output are still added in the order of j. */
typedef struct {
    cp_alloc_policy alloc;
    int k2_rows; /* rows per 8-column block, 1..6; blocks of up to 4 columns use twice as many */
    int j_block; /* columns of A per cache block in k2 and k3; 0 processes all of them at once */
    int gpu_block; /* threads per block on the GPU (one row each); 0 on the CPU */
    int gpu_pad; /* empty rows after each column of the copy of A on the card, only g3; a diagnostic */
} cp_kernel_options;

typedef struct {
    const char *name;
    int id, keeps_a;
    void *(*prepare)(const double *a, int m, int n, int k, const cp_kernel_options *options);
    void (*run)(const void *state, const double *x, double *y);
    void (*release)(void *state);
    double (*transfer_s)(const void *state); /* seconds run has spent copying data to and from a GPU; NULL on the CPU */
} cp_kernel_ops;

/* Time in run outside the product proper: the specification excludes it from the measure. */
static inline double cp_kernel_transfer_s(const cp_kernel_ops *ops, const void *state) {
    return ops->transfer_s ? ops->transfer_s(state) : 0.0;
}

typedef struct {
    const cp_kernel_ops *ops;
    cp_kernel_options options;
    int parallel_init; /* A written by the OpenMP threads instead of the main thread */
    int gpu_units; /* multiprocessors of the card, read at run time; 0 on the CPU */
    int reduce_always; /* diagnostic: sum Y with MPI_Reduce also along a row of one process */
} cp_run_config;

const cp_kernel_ops *cp_kernel_find(const char *name);
/* Local columns of A from which k3f is used even when k is a multiple of 4 (report, section 6.5). */
enum { CP_AUTO_K3_COLUMNS=4096 };
/* The choice made from the measurements (report, section 6.5): k3f when A has at
 * least CP_AUTO_K3_COLUMNS columns or k is not a multiple of 4, k2f otherwise, k1 in a
 * build without AVX2 and FMA. */
const cp_kernel_ops *cp_kernel_auto(int k, int columns);
/* Columns of A per cache block such that the block of X and a 12-row block of A
 * together take three eighths of L2 (report, section 6.4). */
int cp_auto_j_block(int k);
/* Threads per block of g3 for the given rows of A (report, section 7.2): every unit of
 * the card gets the same number of blocks, one unless a block would exceed 512 threads, and a
 * block has at least 64 threads, because below that a unit is not kept busy. */
int cp_auto_gpu_block(int rows, int units);
/* Multiprocessors of the card; defined only in a build with CUDA (src/kernel_cuda.cu). */
int cp_gpu_units(void);
/* Reads CP_KERNEL (auto, the default, or a name), CP_ALLOC (default a64), CP_K2_ROWS
 * (default 6) and CP_JBLOCK (off, auto or a number of columns). Without CP_JBLOCK the
 * automatic kernel uses automatic blocks and a named kernel uses none, so that naming
 * a kernel keeps selecting exactly that kernel. CP_INIT (main or parallel) says who writes
 * A first: by default the OpenMP threads with the automatic kernel, the main thread with
 * a named one. CP_GPU_BLOCK sets the threads per block of g1 to g3 (1..1024); by default g3
 * uses cp_auto_gpu_block and g1 and g2 use 256. CP_GPU_PAD (1..65536, only g3) adds empty rows
 * to the copy of A on the card, to measure what the distance between columns costs
 * (report, section 7.3); by default there are none. CP_REDUCE (auto or always) says whether
 * a row of one process still goes through MPI_Reduce: by default it does not, because there
 * is nothing to sum (dist2d.h); always is the earlier behaviour, kept to measure the
 * difference. rows and columns are the largest numbers of
 * local rows and columns of A among the processes: every process has to make the same choice. */
int cp_read_run_config(cp_run_config *config, int k, int rows, int columns, char *error, size_t capacity);
/* cp_fill_a, written by the main thread or by the OpenMP threads with the static schedule
 * of the kernels, so that on several sockets the pages of A are near the rows' users. */
void cp_fill_a_for_run(double *a, int m, int n, int m0, int n0, const cp_data_config *config, int parallel);
/* KiB of this process on NUMA nodes 0 and 1 and on the node of the calling thread, from
 * /proc/self/numa_maps. A diagnostic: returns 0 and leaves kb alone if the system does not say. */
int cp_numa_memory_kb(long long kb[3]);
#endif
