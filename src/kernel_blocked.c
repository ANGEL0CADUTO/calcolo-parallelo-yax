/* K2 and K3: the partial results of a block of rows and columns stay in registers
 * for the whole loop over j. They are the T00, T01, ... of unroll-and-jam; each
 * accumulator is a named variable because GCC keeps a copy on the stack, written
 * at every j, when they are elements of an array of vectors.
 *
 * Both orders of the sums over j are those of the original kernel, so the versions
 * without FMA give bit-identical results; FMA changes only the rounding.
 *
 * Every micro-kernel continues from the values already in its output, which is what
 * allows the columns of A to be divided into cache blocks (K4): the loop over the
 * blocks is the outermost, so a block of X stays in L2 for all the rows.
 */
#include "kernels.h"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))

/* acc += a*b, in the two versions compared by the experiments. */
#define MADD_m(acc,a,b) _mm256_add_pd((acc),_mm256_mul_pd((a),(b)))
#define MADD_f(acc,a,b) _mm256_fmadd_pd((a),(b),(acc))

#define REP1(M,P) M(0,P)
#define REP2(M,P) REP1(M,P) M(1,P)
#define REP3(M,P) REP2(M,P) M(2,P)
#define REP4(M,P) REP3(M,P) M(3,P)
#define REP5(M,P) REP4(M,P) M(4,P)
#define REP6(M,P) REP5(M,P) M(5,P)
#define REP7(M,P) REP6(M,P) M(6,P)
#define REP8(M,P) REP7(M,P) M(7,P)
#define REP9(M,P) REP8(M,P) M(8,P)
#define REP10(M,P) REP9(M,P) M(9,P)
#define REP11(M,P) REP10(M,P) M(10,P)
#define REP12(M,P) REP11(M,P) M(11,P)

/* ---- K2: A row-major as it is, vectors along the columns of Y, A in broadcast ---- */

/* Eight columns of Y: two vectors for each row of the block. */
#define K2_8_DECL(r,P) __m256d t##r##a=_mm256_loadu_pd(y+(size_t)r*ldy), t##r##b=_mm256_loadu_pd(y+(size_t)r*ldy+4); \
                       const double *row##r=a+(size_t)r*lda;
#define K2_8_UPDATE(r,MADD) { const __m256d value=_mm256_broadcast_sd(row##r+j); \
                              t##r##a=MADD(t##r##a,value,x0); t##r##b=MADD(t##r##b,value,x1); }
#define K2_8_STORE(r,P) _mm256_storeu_pd(y+(size_t)r*ldy,t##r##a); \
                        _mm256_storeu_pd(y+(size_t)r*ldy+4,t##r##b);
#define DEF_K2_8(R,V) \
static NOINLINE void k2_8_##R##V(const double *restrict a, size_t lda, const double *restrict x, \
                                 size_t ldx, size_t n, double *restrict y, size_t ldy) { \
    REP##R(K2_8_DECL,) \
    for (size_t j=0;j<n;++j,x+=ldx) { \
        const __m256d x0=_mm256_loadu_pd(x), x1=_mm256_loadu_pd(x+4); \
        REP##R(K2_8_UPDATE,MADD_##V) \
    } \
    REP##R(K2_8_STORE,) \
}

/* Up to four columns of Y: one vector for each row of the block. */
#define K2_4_DECL(r,P) __m256d t##r=_mm256_loadu_pd(y+(size_t)r*ldy); const double *row##r=a+(size_t)r*lda;
#define K2_M_DECL(r,P) __m256d t##r=_mm256_maskload_pd(y+(size_t)r*ldy,mask); const double *row##r=a+(size_t)r*lda;
#define K2_4_UPDATE(r,MADD) t##r=MADD(t##r,_mm256_broadcast_sd(row##r+j),x0);
#define K2_4_STORE(r,P) _mm256_storeu_pd(y+(size_t)r*ldy,t##r);
#define K2_M_STORE(r,P) _mm256_maskstore_pd(y+(size_t)r*ldy,mask,t##r);
#define DEF_K2_4(R,V) \
static NOINLINE void k2_4_##R##V(const double *restrict a, size_t lda, const double *restrict x, \
                                 size_t ldx, size_t n, double *restrict y, size_t ldy) { \
    REP##R(K2_4_DECL,) \
    for (size_t j=0;j<n;++j,x+=ldx) { \
        const __m256d x0=_mm256_loadu_pd(x); \
        REP##R(K2_4_UPDATE,MADD_##V) \
    } \
    REP##R(K2_4_STORE,) \
}
#define DEF_K2_M(R,V) \
static NOINLINE void k2_m_##R##V(const double *restrict a, size_t lda, const double *restrict x, \
                                 size_t ldx, size_t n, double *restrict y, size_t ldy, __m256i mask) { \
    REP##R(K2_M_DECL,) \
    for (size_t j=0;j<n;++j,x+=ldx) { \
        const __m256d x0=_mm256_maskload_pd(x,mask); \
        REP##R(K2_4_UPDATE,MADD_##V) \
    } \
    REP##R(K2_M_STORE,) \
}

#define FOR_1_6(DEF,V) DEF(1,V) DEF(2,V) DEF(3,V) DEF(4,V) DEF(5,V) DEF(6,V)
#define FOR_1_12(DEF,V) FOR_1_6(DEF,V) DEF(7,V) DEF(8,V) DEF(9,V) DEF(10,V) DEF(11,V) DEF(12,V)
FOR_1_6(DEF_K2_8,m) FOR_1_6(DEF_K2_8,f)
FOR_1_12(DEF_K2_4,m) FOR_1_12(DEF_K2_4,f)
FOR_1_12(DEF_K2_M,m) FOR_1_12(DEF_K2_M,f)

typedef void k2_fn(const double *restrict, size_t, const double *restrict, size_t, size_t,
                   double *restrict, size_t);
typedef void k2_mask_fn(const double *restrict, size_t, const double *restrict, size_t, size_t,
                        double *restrict, size_t, __m256i);
#define LIST6(P,V) {0,P##1##V,P##2##V,P##3##V,P##4##V,P##5##V,P##6##V}
#define LIST12(P,V) {0,P##1##V,P##2##V,P##3##V,P##4##V,P##5##V,P##6##V, \
                     P##7##V,P##8##V,P##9##V,P##10##V,P##11##V,P##12##V}
static k2_fn *const k2_8[2][7]={LIST6(k2_8_,m),LIST6(k2_8_,f)};
static k2_fn *const k2_4[2][13]={LIST12(k2_4_,m),LIST12(k2_4_,f)};
static k2_mask_fn *const k2_mask[2][13]={LIST12(k2_m_,m),LIST12(k2_m_,f)};

typedef struct { const double *a; int m, n, k, rows, j_block; } k2_state;

static void *k2_prepare(const double *a, int m, int n, int k, const cp_kernel_options *options) {
    k2_state *state=malloc(sizeof(*state));
    if (state) *state=(k2_state){a,m,n,k,options->k2_rows,options->j_block};
    return state;
}

static int min_int(int a, int b) { return a<b ? a : b; }

/* Columns of A per cache block: all of them when blocks are off or as large as n. */
static int block_columns(int j_block, int n) { return j_block>0 && j_block<n ? j_block : n; }

/* Rows go in groups of 2*rows: the 8-column blocks take them rows at a time,
 * the blocks of up to 4 columns all together, so both have 2*rows accumulators.
 * All the loops over the groups have the same static schedule, so that each
 * thread keeps its groups: nowait is safe and the pages of Y follow their users. */
static void k2_run(const k2_state *s, const double *x, double *y, const int fma) {
    const int m=s->m, n=s->n, k=s->k, rows8=s->rows, rows4=2*rows8;
    const int groups=m/rows4+(m%rows4!=0), block=block_columns(s->j_block,n);
    #pragma omp parallel
    {
        #pragma omp for schedule(static) nowait
        for (int group=0;group<groups;++group) {
            const int first=group*rows4;
            memset(y+(size_t)first*k,0,sizeof(double)*(size_t)min_int(rows4,m-first)*(size_t)k);
        }
        for (int j0=0,columns=0;j0<n;j0+=columns) {
            columns=min_int(block,n-j0);
            const double *xj=x+(size_t)j0*k;
            #pragma omp for schedule(static) nowait
            for (int group=0;group<groups;++group) {
                const int first=group*rows4, count=min_int(rows4,m-first);
                const double *a=s->a+(size_t)first*n+j0;
                double *out=y+(size_t)first*k;
                int t=0;
                for (;k-t>=8;t+=8)
                    for (int r=0;r<count;r+=rows8)
                        k2_8[fma][min_int(rows8,count-r)](a+(size_t)r*n,n,xj+t,k,columns,out+(size_t)r*k+t,k);
                if (k-t>=4) {
                    k2_4[fma][count](a,n,xj+t,k,columns,out+t,k);
                    t+=4;
                }
                if (k-t>0) {
                    const int lanes=k-t;
                    const __m256i mask=_mm256_set_epi64x(0,lanes>2 ? -1 : 0,lanes>1 ? -1 : 0,-1);
                    k2_mask[fma][count](a,n,xj+t,k,columns,out+t,k,mask);
                }
            }
        }
    }
}

static void k2m_run(const void *state, const double *x, double *y) { k2_run(state,x,y,0); }
static void k2f_run(const void *state, const double *x, double *y) { k2_run(state,x,y,1); }

const cp_kernel_ops cp_k2m_ops={"k2m",2,1,k2_prepare,k2m_run,free,NULL};
const cp_kernel_ops cp_k2f_ops={"k2f",3,1,k2_prepare,k2f_run,free,NULL};

/* ---- K3: A in panels of 12 rows, vectors along the rows of A, X in broadcast ----
 * A panel holds, for each column j of A, 12 consecutive values: one stream that
 * the prefetcher follows. The last panel is padded with zeros, so one micro-kernel
 * per block width serves any m, and every vector lane is useful for any k. */
#define PANEL_ROWS 12
#define K3_DECL(c,P) __m256d u0##c=_mm256_loadu_pd(out+(size_t)c*PANEL_ROWS), u1##c=_mm256_loadu_pd(out+(size_t)c*PANEL_ROWS+4), \
                             u2##c=_mm256_loadu_pd(out+(size_t)c*PANEL_ROWS+8);
#define K3_UPDATE(c,MADD) { const __m256d value=_mm256_broadcast_sd(x+c); \
                            u0##c=MADD(u0##c,a0,value); u1##c=MADD(u1##c,a1,value); u2##c=MADD(u2##c,a2,value); }
#define K3_STORE(c,P) _mm256_storeu_pd(out+(size_t)c*PANEL_ROWS,u0##c); \
                      _mm256_storeu_pd(out+(size_t)c*PANEL_ROWS+4,u1##c); \
                      _mm256_storeu_pd(out+(size_t)c*PANEL_ROWS+8,u2##c);
#define DEF_K3(KB,V) \
static NOINLINE void k3_##KB##V(const double *restrict panel, const double *restrict x, size_t ldx, \
                                size_t n, double *restrict out) { \
    REP##KB(K3_DECL,) \
    for (size_t j=0;j<n;++j,x+=ldx,panel+=PANEL_ROWS) { \
        const __m256d a0=_mm256_load_pd(panel), a1=_mm256_load_pd(panel+4), a2=_mm256_load_pd(panel+8); \
        REP##KB(K3_UPDATE,MADD_##V) \
    } \
    REP##KB(K3_STORE,) \
}
DEF_K3(1,m) DEF_K3(2,m) DEF_K3(3,m) DEF_K3(4,m)
DEF_K3(1,f) DEF_K3(2,f) DEF_K3(3,f) DEF_K3(4,f)
typedef void k3_fn(const double *restrict, const double *restrict, size_t, size_t, double *restrict);
static k3_fn *const k3[2][5]={{0,k3_1m,k3_2m,k3_3m,k3_4m},{0,k3_1f,k3_2f,k3_3f,k3_4f}};

typedef struct { double *panels; int m, n, k, count, fours, threes, rest, j_block; } k3_state;

static void k3_release(void *opaque) {
    k3_state *s=opaque;
    if (s) free(s->panels);
    free(s);
}

static void *k3_prepare(const double *a, int m, int n, int k, const cp_kernel_options *options) {
    k3_state *s=calloc(1,sizeof(*s));
    if (!s) return NULL;
    /* Columns in blocks of 4 and 3, which keep at least 9 independent accumulators. */
    const int q=k/4, r=k%4;
    if (r==1 && q>=2) { s->fours=q-2; s->threes=3; }
    else if (r==1 && q==1) { s->threes=1; s->rest=2; }
    else if (r==2 && q>=1) { s->fours=q-1; s->threes=2; }
    else { s->fours=q; if (r==3) s->threes=1; else s->rest=r; }
    s->m=m; s->n=n; s->k=k; s->count=m/PANEL_ROWS+(m%PANEL_ROWS!=0); s->j_block=options->j_block;
    /* Vector loads of the panels need at least 32-byte alignment. */
    const cp_alloc_policy policy=options->alloc==CP_ALLOC_LEGACY ? CP_ALLOC_A64 : options->alloc;
    s->panels=cp_alloc_matrix((size_t)s->count*PANEL_ROWS,(size_t)n,policy);
    if (!s->panels) { free(s); return NULL; }
    /* Same schedule as run: with several sockets the pages follow their users. */
    #pragma omp parallel for schedule(static)
    for (int p=0;p<s->count;++p) {
        double *panel=s->panels+(size_t)p*PANEL_ROWS*n;
        const int first=p*PANEL_ROWS;
        for (int j=0;j<n;++j)
            for (int r2=0;r2<PANEL_ROWS;++r2)
                panel[(size_t)j*PANEL_ROWS+r2]=first+r2<m ? a[(size_t)(first+r2)*n+j] : 0.0;
    }
    return s;
}

static void k3_copy(const double *out, double *y, int rows, int k, int columns) {
    for (int c=0;c<columns;++c)
        for (int r=0;r<rows;++r)
            y[(size_t)r*k+c]=out[(size_t)c*PANEL_ROWS+r];
}

static void k3_load(const double *y, double *out, int rows, int k, int columns) {
    for (int c=0;c<columns;++c)
        for (int r=0;r<PANEL_ROWS;++r)
            out[(size_t)c*PANEL_ROWS+r]=r<rows ? y[(size_t)r*k+c] : 0.0;
}

/* One group of columns of Y on one panel: from zero on the first cache block of
 * columns of A, from the values already in Y on the following ones. */
static inline void k3_update(k3_fn *micro, int width, const double *panel, const double *x, int k, int columns,
                             double *row, int rows, int first_block) {
    double out[PANEL_ROWS*4];
    if (first_block) memset(out,0,sizeof(double)*PANEL_ROWS*(size_t)width);
    else k3_load(row,out,rows,k,width);
    micro(panel,x,k,columns,out);
    k3_copy(out,row,rows,k,width);
}

static void k3_run(const k3_state *s, const double *x, double *y, const int fma) {
    const int m=s->m, n=s->n, k=s->k, block=block_columns(s->j_block,n);
    #pragma omp parallel
    {
        int j0=0, columns=0;
        do { /* at least once: with n=0 Y must still be set to zero */
            columns=min_int(block,n-j0);
            const double *xj=x+(size_t)j0*k;
            /* Same static schedule at every block, as in k2_run. */
            #pragma omp for schedule(static) nowait
            for (int p=0;p<s->count;++p) {
                const double *panel=s->panels+((size_t)p*n+(size_t)j0)*PANEL_ROWS;
                const int first=p*PANEL_ROWS, rows=min_int(PANEL_ROWS,m-first);
                double *row=y+(size_t)first*k;
                int t=0;
                for (int b=0;b<s->fours;++b,t+=4) k3_update(k3[fma][4],4,panel,xj+t,k,columns,row+t,rows,j0==0);
                for (int b=0;b<s->threes;++b,t+=3) k3_update(k3[fma][3],3,panel,xj+t,k,columns,row+t,rows,j0==0);
                if (s->rest) k3_update(k3[fma][s->rest],s->rest,panel,xj+t,k,columns,row+t,rows,j0==0);
            }
            j0+=columns;
        } while (j0<n);
    }
}

static void k3m_run(const void *state, const double *x, double *y) { k3_run(state,x,y,0); }
static void k3f_run(const void *state, const double *x, double *y) { k3_run(state,x,y,1); }

const cp_kernel_ops cp_k3m_ops={"k3m",4,0,k3_prepare,k3m_run,k3_release,NULL};
const cp_kernel_ops cp_k3f_ops={"k3f",5,0,k3_prepare,k3f_run,k3_release,NULL};

#else
/* ISO C requires a translation unit to contain at least one declaration. */
extern int cp_kernel_blocked_unavailable;
#endif
