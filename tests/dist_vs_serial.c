/* Direct functional test required by the specification: the distributed product
 * against the minimal serial implementation, element by element.
 *
 * The matrices do not come from the project's generators: process (0,0) builds global
 * A and X with its own sequence, distributes them with the preprocessing functions of
 * dist2d, runs the product, gathers Y and compares it with cp_kernel_serial on the
 * global data. X changes between two rounds, so a kernel keeping stale data fails.
 *
 * Usage: dist_vs_serial M N k repetitions Pr Pc, with
 *   CP_DATA=mixed|cancel|zero, CP_SEED, and the usual CP_KERNEL, CP_ALLOC, CP_JBLOCK. */
#include "dist2d.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { MIXED, CANCEL, ZERO } test_data;

static double next_unit(uint64_t *state) {
    *state=*state*UINT64_C(6364136223846793005)+UINT64_C(1442695040888963407);
    return (double)(*state>>11)*0x1p-53;
}

/* MIXED: values in (-1,1) scaled by powers of two that change with row and column, so
 * that terms of very different sizes must not disappear in the comparison.
 * CANCEL: column n-1-j of A is minus column j and row n-1-j of X equals row j: the
 * partial sums grow and then cancel, and only rounding is left. */
static void fill_a(double *a, int m, int n, test_data data, uint64_t *state) {
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        const int mirror=n-1-j;
        double value=2.0*next_unit(state)-1.0;
        if (data==CANCEL) value=mirror<j ? -a[(size_t)i*n+mirror] : ldexp(fabs(value)+0.5,i%5);
        else if (data==ZERO) value=0.0;
        else value=ldexp(value,i%9-4);
        a[(size_t)i*n+j]=value;
    }
}

static void fill_x(double *x, int n, int k, test_data data, uint64_t *state) {
    for (int j=0;j<n;++j) for (int t=0;t<k;++t) {
        const int mirror=n-1-j;
        double value=2.0*next_unit(state)-1.0;
        if (data==CANCEL) value=mirror<j ? x[(size_t)mirror*k+t] : ldexp(fabs(value)+0.5,t%3);
        else if (data==MIXED) value=ldexp(value,(j+t)%7-3);
        x[(size_t)j*k+t]=value;
    }
}

static void compare(const double *y, const double *serial, const double *a, const double *x,
                    int m, int n, int k, cp_validation *validation) {
    for (int i=0;i<m;++i) for (int t=0;t<k;++t) {
        long double sum_abs=0.0L;
        for (int j=0;j<n;++j) sum_abs+=fabsl((long double)a[(size_t)i*n+j]*x[(size_t)j*k+t]);
        cp_check_value(y[(size_t)i*k+t],serial[(size_t)i*k+t],sum_abs,n,validation);
    }
}

static int fail(const char *message) {
    fprintf(stderr,"CP_ERROR: %s\n",message);
    MPI_Abort(MPI_COMM_WORLD,2);
    return EXIT_FAILURE;
}

int main(int argc, char **argv) {
    int provided, rank, processes;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&processes);
    if (argc!=7) return fail("Usage: dist_vs_serial M N k repetitions Pr Pc");
    const int m=cp_positive_int(argv[1]), n=cp_positive_int(argv[2]), k=cp_positive_int(argv[3]);
    const int reps=cp_positive_int(argv[4]);
    const int dims[2]={cp_positive_int(argv[5]),cp_positive_int(argv[6])};
    if (m<1 || n<1 || k<1 || reps<1 || dims[0]<1 || dims[1]<1 || (long long)dims[0]*dims[1]!=processes)
        return fail("invalid arguments");
    const char *name=getenv("CP_DATA"), *seed_text=getenv("CP_SEED");
    test_data data=MIXED;
    if (name && !strcmp(name,"cancel")) data=CANCEL;
    else if (name && !strcmp(name,"zero")) data=ZERO;
    else if (name && *name && strcmp(name,"mixed")) return fail("CP_DATA must be mixed, cancel or zero");
    const uint64_t seed=seed_text && *seed_text ? strtoull(seed_text,NULL,10) : UINT64_C(1);
    cp_run_config run;
    char error[160];
    int first_row, rows, first_column, columns;
    cp_partition(m,dims[0],0,&first_row,&rows);
    cp_partition(n,dims[1],0,&first_column,&columns);
    if (!cp_read_run_config(&run,k,rows,columns,error,sizeof(error))) return fail(error);
    cp_dist dist;
    if (!cp_dist_create(&dist,MPI_COMM_WORLD,dims,m,n,k)) return fail("local MPI count exceeds INT_MAX");
    omp_set_dynamic(0);
    int threads=1;
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }
    double *a=cp_alloc_matrix((size_t)dist.mloc,(size_t)dist.nloc,run.options.alloc);
    double *x=cp_alloc_matrix((size_t)dist.nloc,(size_t)k,run.options.alloc);
    double *y=cp_alloc_matrix((size_t)dist.mloc,(size_t)k,run.options.alloc);
    double *global_a=NULL,*global_x=NULL,*global_y=NULL,*serial=NULL;
    const int root=dist.grid_rank==0;
    uint64_t state=seed^UINT64_C(0x9e3779b97f4a7c15);
    if (root) {
        global_a=cp_calloc_matrix((size_t)m,(size_t)n);
        global_x=cp_calloc_matrix((size_t)n,(size_t)k);
        global_y=cp_calloc_matrix((size_t)m,(size_t)k);
        serial=cp_calloc_matrix((size_t)m,(size_t)k);
        if (!global_a || !global_x || !global_y || !serial) return fail("allocation failed");
        fill_a(global_a,m,n,data,&state);
    }
    if (!a || !x || !y) return fail("allocation failed");
    cp_dist_scatter_a(&dist,global_a,a);
    if (!cp_dist_prepare(&dist,a,&run)) return fail("kernel preparation failed");
    if (!run.ops->keeps_a) { free(a); a=NULL; }
    cp_validation validation={0};
    long double checksum=0.0L;
    double elapsed=0.0;
    for (int round=0;round<2;++round) {
        if (root) {
            fill_x(global_x,n,k,data,&state);
            cp_kernel_serial(global_a,global_x,serial,m,n,k);
        }
        cp_dist_scatter_x(&dist,global_x,x);
        MPI_Barrier(dist.grid);
        const double start=MPI_Wtime();
        for (int rep=0;rep<reps;++rep) cp_dist_product(&dist,x,y);
        elapsed+=MPI_Wtime()-start;
        cp_dist_gather_y(&dist,y,global_y);
        if (root) {
            compare(global_y,serial,global_a,global_x,m,n,k,&validation);
            checksum=0.0L;
            for (size_t q=0;q<(size_t)m*k;++q) checksum+=global_y[q];
        }
    }
    double max_elapsed;
    MPI_Reduce(&elapsed,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,0,dist.grid);
    int exit_code=EXIT_SUCCESS;
    if (root) {
        const double avg=max_elapsed/(2.0*reps);
        if (validation.failed) {
            fprintf(stderr,"CP_ERROR: distributed result differs from the minimal serial kernel\n");
            exit_code=EXIT_FAILURE;
        }
        printf("DIST_VS_SERIAL M=%d N=%d k=%d p=%d grid=%dx%d threads=%d threads_min=%d threads_max=%d "
               "reps=%d dataset=%s seed=%" PRIu64 " avg_s=%.12g GFLOPS=%.8g checksum=%.17Le validation=%s "
               "max_scaled_error=%.8Le max_abs_error=%.8Le checked=%llu nonfinite=%d "
               "kernel=dist_vs_serial timing_scope=bcast_kernel_reduce local_kernel=%s alloc=%s k2_rows=%d j_block=%d\n",
               m,n,k,processes,dims[0],dims[1],threads,threads,threads,reps,
               name && *name ? name : "mixed",seed,avg,2.0*(double)m*n*k/(avg*1e9),checksum,
               validation.failed ? "FAIL" : "PASS_FULL",validation.max_scaled_error,validation.max_abs_error,
               validation.checked,validation.nonfinite,run.ops->name,cp_alloc_name(run.options.alloc),
               run.options.k2_rows,run.options.j_block);
    }
    free(a); free(x); free(y); free(global_a); free(global_x); free(global_y); free(serial);
    cp_dist_free(&dist);
    MPI_Finalize();
    return exit_code;
}
