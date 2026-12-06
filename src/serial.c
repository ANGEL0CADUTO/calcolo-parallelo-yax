#define _POSIX_C_SOURCE 200809L
#include "common.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)!=0) {
        perror("CP_ERROR: clock_gettime"); exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9;
}

int main(int argc, char **argv) {
    if (argc!=5) {
        fprintf(stderr,"CP_ERROR: Usage: %s M N k repetitions\n",argv[0]);
        return EXIT_FAILURE;
    }
    int m=cp_positive_int(argv[1]), n=cp_positive_int(argv[2]);
    int k=cp_positive_int(argv[3]), reps=cp_positive_int(argv[4]);
    if (m<1 || n<1 || k<1 || reps<1) {
        fprintf(stderr,"CP_ERROR: M,N,k,repetitions must be positive decimal integers <= INT_MAX\n");
        return EXIT_FAILURE;
    }
    cp_data_config config;
    char error[160];
    if (!cp_read_data_config(&config,error,sizeof(error))) {
        fprintf(stderr,"CP_ERROR: %s\n",error); return EXIT_FAILURE;
    }
    double *a=cp_calloc_matrix((size_t)m,(size_t)n);
    double *x=cp_calloc_matrix((size_t)n,(size_t)k);
    double *y=cp_calloc_matrix((size_t)m,(size_t)k);
    if (!a || !x || !y) {
        fprintf(stderr,"CP_ERROR: Allocation failed or dimensions exceed addressable size\n");
        free(a); free(x); free(y); return EXIT_FAILURE;
    }
    cp_fill_a(a,m,n,0,0,&config); cp_fill_x(x,n,k,0,&config);
    cp_kernel_serial(a,x,y,m,n,k);
    cp_validation validation={0};
    cp_validate_block(y,m,n,k,0,m,&config,&validation);
    const double start=now_seconds();
    for (int rep=0;rep<reps;++rep) cp_kernel_serial(a,x,y,m,n,k);
    const double elapsed=now_seconds()-start, avg=elapsed/reps;
    cp_validate_block(y,m,n,k,0,m,&config,&validation);
    long double checksum=0.0L;
    for (size_t index=0;index<(size_t)m*k;++index) checksum+=y[index];
    const int timing_valid=isfinite(avg) && avg>0.0;
    if (!timing_valid) fprintf(stderr,"CP_ERROR: Nonpositive or nonfinite measured duration\n");
    if (validation.failed) fprintf(stderr,"CP_ERROR: Numerical validation failed\n");
    const char *status=validation.failed ? "FAIL" :
                        cp_full_validation(m,n,k) ? "PASS_FULL" : "PASS_SAMPLED";
    printf("SERIAL M=%d N=%d k=%d reps=%d threads=1 dataset=%s seed=%" PRIu64
           " avg_s=%.12g GFLOPS=%.8g checksum=%.17Le validation=%s "
           "max_scaled_error=%.8Le max_abs_error=%.8Le checked=%llu nonfinite=%d "
           "DBL_MANT_DIG=%d LDBL_MANT_DIG=%d kernel=serial_minimal timing_scope=kernel_only\n",
           m,n,k,reps,cp_dataset_name(config.dataset),config.seed,avg,
           timing_valid ? 2.0*(double)m*n*k/(avg*1e9) : 0.0,checksum,status,
           validation.max_scaled_error,validation.max_abs_error,
           validation.checked,validation.nonfinite,DBL_MANT_DIG,LDBL_MANT_DIG);
    free(a); free(x); free(y);
    return validation.failed || !timing_valid ? EXIT_FAILURE : EXIT_SUCCESS;
}
