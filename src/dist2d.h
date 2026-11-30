#ifndef CP_DIST2D_H
#define CP_DIST2D_H
#include "kernels.h"
#include <mpi.h>

/* Distributed product Y = A*X on a Pr x Pc process grid.
 *
 * Process (r,c) owns the block of A with rows m0..m0+mloc-1 and columns n0..n0+nloc-1;
 * the first coordinates take one element more when the division has a remainder, and
 * blocks may be empty. X lives on row 0 of the grid, Y on column 0 and, like A, both are
 * row-major and contiguous: X_c has nloc rows and k columns, Y_r has mloc rows and k columns.
 *
 * Every function is collective on the grid unless it says otherwise. MPI is called only
 * by the thread calling these functions (MPI_THREAD_FUNNELED is enough), the kernel may
 * use OpenMP inside. Typical use:
 *     cp_dist_create, fill or cp_dist_scatter_a the local A,
 *     cp_dist_prepare (not timed), then cp_dist_product as many times as needed. */
typedef struct {
    MPI_Comm grid, row, col;
    int processes, grid_rank, dims[2], my_row, my_col;
    int m, n, k;
    int m0, mloc, n0, nloc;
    int xcount, ycount;           /* local lengths of X and Y, in doubles */
    const cp_kernel_ops *ops;
    void *state;
    double *partial;              /* this process's part of Y, before the sum along the row */
    int direct;                   /* the row has one process: the kernel writes Y itself */
} cp_dist;

/* dims[0]*dims[1] must equal the size of comm. Returns 0 when this process's X or Y
 * would be too long for an MPI count: the caller must then abort on d->grid. */
int cp_dist_create(cp_dist *d, MPI_Comm comm, const int dims[2], int m, int n, int k);

/* Preprocessing of the local block, outside the measured time; local to the process.
 * If run->ops->keeps_a is zero the caller may free a afterwards. Returns 0 on failure. */
int cp_dist_prepare(cp_dist *d, const double *a, const cp_run_config *run);

/* One product. x has nloc*k elements on every process: input on row 0, overwritten by
 * the replica of X elsewhere. y has mloc*k elements: output on column 0, untouched
 * elsewhere. x, y and the block of A must not overlap. When a row of the grid has one process
 * there is nothing to sum and the kernel writes Y directly: MPI_Reduce would only copy it, with
 * one thread, after all the threads have written it (report, section 4.2). */
void cp_dist_product(const cp_dist *d, double *x, double *y);

/* The same product with a timestamp around each phase, for the diagnostic batch.
 * With sync a barrier on the grid precedes each phase. */
enum { CP_PH_BCAST, CP_PH_KERNEL, CP_PH_REDUCE, CP_PH_WAIT, CP_PH_ITER, CP_PH_FIELDS };
void cp_dist_product_phases(const cp_dist *d, double *x, double *y, int sync, double out[CP_PH_FIELDS]);

/* Seconds this process has spent so far copying data to and from a GPU inside the products. */
double cp_dist_transfer_s(const cp_dist *d);

/* Releases what create and prepare allocated, including the communicators. */
void cp_dist_free(cp_dist *d);

/* Preprocessing from global matrices held by the process (0,0), for tests and for
 * callers that do not generate the data from global indices. Outside the measured time.
 * The global buffers are read or written only on process (0,0). */
void cp_dist_scatter_a(const cp_dist *d, const double *global, double *local);
void cp_dist_scatter_x(const cp_dist *d, const double *global, double *local);
void cp_dist_gather_y(const cp_dist *d, const double *local, double *global);
#endif
