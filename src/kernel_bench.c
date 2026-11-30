/* One process, no MPI: the measured time contains only the local kernel, for the
 * comparisons between kernels. The kernel and the allocation come from CP_KERNEL,
 * CP_ALLOC, CP_K2_ROWS and CP_JBLOCK; threads and binding from the OpenMP environment. */
#define _GNU_SOURCE
#include "kernels.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc!=5) {
        fprintf(stderr,"CP_ERROR: Usage: %s M N k repetitions\n",argv[0]);
        return EXIT_FAILURE;
    }
    const int m=cp_positive_int(argv[1]), n=cp_positive_int(argv[2]);
    const int k=cp_positive_int(argv[3]), reps=cp_positive_int(argv[4]);
    if (m<1 || n<1 || k<1 || reps<1) {
        fprintf(stderr,"CP_ERROR: M,N,k,repetitions must be positive decimal integers <= INT_MAX\n");
        return EXIT_FAILURE;
    }
    cp_data_config data;
    cp_run_config run;
    char error[160];
    if (!cp_read_data_config(&data,error,sizeof(error)) || !cp_read_run_config(&run,k,m,n,error,sizeof(error))) {
        fprintf(stderr,"CP_ERROR: %s\n",error);
        return EXIT_FAILURE;
    }
    double *a=cp_alloc_matrix((size_t)m,(size_t)n,run.options.alloc);
    double *x=cp_alloc_matrix((size_t)n,(size_t)k,run.options.alloc);
    double *y=cp_alloc_matrix((size_t)m,(size_t)k,run.options.alloc);
    if (!a || !x || !y) {
        fprintf(stderr,"CP_ERROR: Allocation failed or dimensions exceed addressable size\n");
        return EXIT_FAILURE;
    }
    omp_set_dynamic(0);
    cp_fill_a_for_run(a,m,n,0,0,&data,run.parallel_init); cp_fill_x(x,n,k,0,&data);
    const double prepare_start=omp_get_wtime();
    void *state=run.ops->prepare(a,m,n,k,&run.options);
    const double prepare_s=omp_get_wtime()-prepare_start;
    if (!state) {
        fprintf(stderr,"CP_ERROR: Kernel preparation failed\n");
        return EXIT_FAILURE;
    }
    if (!run.ops->keeps_a) { free(a); a=NULL; }
    run.ops->run(state,x,y);
    cp_validation validation={0};
    cp_validate_block(y,m,n,k,0,m,&data,&validation);
    const double moved_before=cp_kernel_transfer_s(run.ops,state);
    const double start=omp_get_wtime();
    for (int rep=0;rep<reps;++rep) run.ops->run(state,x,y);
    const double moved=cp_kernel_transfer_s(run.ops,state)-moved_before;
    const double elapsed=omp_get_wtime()-start-moved, avg=elapsed/reps;
    cp_validate_block(y,m,n,k,0,m,&data,&validation);
    long double checksum=0.0L;
    for (size_t index=0;index<(size_t)m*k;++index) checksum+=y[index];
    int threads=1;
    int *cpus=calloc((size_t)omp_get_max_threads(),sizeof(int));
    if (!cpus) { fprintf(stderr,"CP_ERROR: Allocation failed\n"); return EXIT_FAILURE; }
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
        cpus[omp_get_thread_num()]=sched_getcpu();
    }
    const int timing_valid=isfinite(avg) && avg>0.0;
    if (!timing_valid) fprintf(stderr,"CP_ERROR: Nonpositive or nonfinite measured duration\n");
    if (validation.failed) fprintf(stderr,"CP_ERROR: Numerical validation failed\n");
    const char *status=validation.failed ? "FAIL" :
                       cp_full_validation(m,n,k) ? "PASS_FULL" : "PASS_SAMPLED";
    printf("KERNEL_BENCH M=%d N=%d k=%d reps=%d threads=%d dataset=%s seed=%" PRIu64
           " avg_s=%.12g GFLOPS=%.8g checksum=%.17Le validation=%s "
           "max_scaled_error=%.8Le max_abs_error=%.8Le checked=%llu nonfinite=%d "
           "DBL_MANT_DIG=%d LDBL_MANT_DIG=%d kernel=kernel_bench timing_scope=kernel_only "
           "local_kernel=%s alloc=%s k2_rows=%d j_block=%d prepare_s=%.6g init=%s transfer_s=%.6g gpu_block=%d gpu_units=%d gpu_pad=%d cpus=",
           m,n,k,reps,threads,cp_dataset_name(data.dataset),data.seed,avg,
           timing_valid ? 2.0*(double)m*n*k/(avg*1e9) : 0.0,checksum,status,
           validation.max_scaled_error,validation.max_abs_error,
           validation.checked,validation.nonfinite,DBL_MANT_DIG,LDBL_MANT_DIG,
           run.ops->name,cp_alloc_name(run.options.alloc),run.options.k2_rows,run.options.j_block,prepare_s,
           run.parallel_init ? "parallel" : "main",moved/reps,run.options.gpu_block,run.gpu_units,run.options.gpu_pad);
    for (int t=0;t<threads;++t) printf("%s%d",t ? "," : "",cpus[t]);
    printf("\n");
    run.ops->release(state);
    free(a); free(x); free(y); free(cpus);
    return validation.failed || !timing_valid ? EXIT_FAILURE : EXIT_SUCCESS;
}
