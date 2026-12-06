/* dgemm of a BLAS library as a reference for the measurements, not part of the kernel: built
 * only with make BLAS=name (openblas or mkl), and never chosen automatically.
 *
 *   <name>n  the natural form of the library, Y = A*X with column-major matrices: A is copied
 *            by columns once, in prepare; X and Y are transposed at every product, inside the
 *            measured time, because that is what this form costs with row-major data;
 *   <name>t  no copies at all: row-major matrices are the transposes seen by the library, and
 *            Y^T = X^T * A^T is a product with k rows.
 * Both are measured because a library can treat the two shapes very differently.
 */
#include "kernels.h"
#include <stdlib.h>
#include <string.h>

/* Fortran interface, 32-bit integers. */
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b, const int *ldb,
            const double *beta, double *c, const int *ldc);

typedef struct { const double *a; double *columns, *xt, *yt; int m, n, k; } blas_state;

static void blas_release(void *opaque) {
    blas_state *s=opaque;
    if (s) { free(s->columns); free(s->xt); free(s->yt); }
    free(s);
}

static void *blast_prepare(const double *a, int m, int n, int k, const cp_kernel_options *options) {
    (void)options;
    blas_state *s=calloc(1,sizeof(*s));
    if (s) { s->a=a; s->m=m; s->n=n; s->k=k; }
    return s;
}

static void *blasn_prepare(const double *a, int m, int n, int k, const cp_kernel_options *options) {
    blas_state *s=blast_prepare(a,m,n,k,options);
    if (!s) return NULL;
    const cp_alloc_policy policy=options->alloc==CP_ALLOC_LEGACY ? CP_ALLOC_A64 : options->alloc;
    s->columns=cp_alloc_matrix((size_t)n,(size_t)m,policy);
    s->xt=cp_alloc_matrix((size_t)k,(size_t)n,policy);
    s->yt=cp_alloc_matrix((size_t)k,(size_t)m,policy);
    if (!s->columns || !s->xt || !s->yt) { blas_release(s); return NULL; }
    s->a=NULL;
    #pragma omp parallel for schedule(static)
    for (int j=0;j<n;++j)
        for (int i=0;i<m;++i) s->columns[(size_t)j*m+i]=a[(size_t)i*n+j];
    return s;
}

/* The library needs positive leading dimensions: empty blocks never reach it. */
static int blas_empty(const blas_state *s, double *y) {
    if (s->m>0 && s->n>0) return 0;
    memset(y,0,sizeof(double)*(size_t)s->m*(size_t)s->k);
    return 1;
}

static void blasn_run(const void *opaque, const double *x, double *y) {
    const blas_state *s=opaque;
    const int m=s->m, n=s->n, k=s->k;
    const double one=1.0, zero=0.0;
    if (blas_empty(s,y)) return;
    #pragma omp parallel for schedule(static)
    for (int j=0;j<n;++j)
        for (int t=0;t<k;++t) s->xt[(size_t)t*n+j]=x[(size_t)j*k+t];
    dgemm_("N","N",&m,&k,&n,&one,s->columns,&m,s->xt,&n,&zero,s->yt,&m);
    #pragma omp parallel for schedule(static)
    for (int i=0;i<m;++i)
        for (int t=0;t<k;++t) y[(size_t)i*k+t]=s->yt[(size_t)t*m+i];
}

static void blast_run(const void *opaque, const double *x, double *y) {
    const blas_state *s=opaque;
    const int m=s->m, n=s->n, k=s->k;
    const double one=1.0, zero=0.0;
    if (blas_empty(s,y)) return;
    dgemm_("N","N",&k,&m,&n,&one,x,&k,s->a,&n,&zero,y,&k);
}

const cp_kernel_ops cp_blasn_ops={CP_BLAS "n",10,0,blasn_prepare,blasn_run,blas_release,NULL};
const cp_kernel_ops cp_blast_ops={CP_BLAS "t",11,1,blast_prepare,blast_run,blas_release,NULL};
