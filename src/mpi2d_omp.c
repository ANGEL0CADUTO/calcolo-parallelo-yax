/* Measuring program for the distributed product (dist2d.h): command line, reproducible
 * data, timing, numerical validation, report. Preprocessing and validation are outside
 * the timed Bcast + local product + Reduce repetitions.
 */
#include "dist2d.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *thread_support_name(int support) {
    switch (support) {
        case MPI_THREAD_SINGLE: return "single";
        case MPI_THREAD_FUNNELED: return "funneled";
        case MPI_THREAD_SERIALIZED: return "serialized";
        case MPI_THREAD_MULTIPLE: return "multiple";
        default: return "unknown";
    }
}

/* Diagnostic phase timing (CP_PHASE_TIMING). It never replaces the ordinary
 * measurement: a second batch with the same repetitions runs after it.
 *   phases      timestamps only; a phase time includes waiting for peers,
 *               exactly as in the ordinary product.
 *   phases_sync a grid barrier before each phase, so each phase starts
 *               together on all ranks; waiting moves into the barrier time.
 * Per repetition and rank: Bcast, kernel, Reduce, barrier wait, iteration.
 */
enum { PH_OFF, PH_ON, PH_SYNC };
static const char *const phase_mode_names[]={"off","phases","phases_sync"};
static const char *const phase_field_names[CP_PH_FIELDS]={"bcast","kernel","reduce","wait","iter"};

static int read_phase_mode(int *mode, char *error, size_t capacity) {
    const char *name=getenv("CP_PHASE_TIMING");
    *mode=PH_OFF;
    if (!name || !*name) return 1;
    for (int value=PH_OFF;value<=PH_SYNC;++value)
        if (!strcmp(name,phase_mode_names[value])) { *mode=value; return 1; }
    snprintf(error,capacity,"CP_PHASE_TIMING must be off, phases or phases_sync");
    return 0;
}

static int compare_double(const void *p, const void *q) {
    const double a=*(const double *)p, b=*(const double *)q;
    return (a>b)-(a<b);
}

/* mean, median, min, max of one field over all repetitions. */
static void phase_stats(const double *samples, int reps, int field, double *scratch,
                        double stats[4]) {
    double sum=0.0;
    for (int r=0;r<reps;++r) { scratch[r]=samples[(size_t)r*CP_PH_FIELDS+field]; sum+=scratch[r]; }
    qsort(scratch,(size_t)reps,sizeof(double),compare_double);
    stats[0]=sum/reps;
    stats[1]=reps%2 ? scratch[reps/2] : 0.5*(scratch[reps/2-1]+scratch[reps/2]);
    stats[2]=scratch[0];
    stats[3]=scratch[reps-1];
}

int main(int argc, char **argv) {
    int provided;
    if (MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided)!=MPI_SUCCESS) {
        fprintf(stderr,"CP_ERROR: MPI_Init_thread failed\n");
        return EXIT_FAILURE;
    }
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); 
    MPI_Comm_size(MPI_COMM_WORLD,&processes);
    int ok=provided>=MPI_THREAD_FUNNELED, all_ok;
    MPI_Allreduce(&ok,&all_ok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!all_ok) {
        if (rank==0) fprintf(stderr,"CP_ERROR: MPI_THREAD_FUNNELED is required but unavailable\n");
        MPI_Finalize(); return EXIT_FAILURE;
    }
    int m=-1,n=-1,k=-1,reps=-1,dims[2]={0,0};
    char error[160]={0};
    cp_data_config config;
    int phase_mode=PH_OFF;
    cp_run_config run;
    ok=cp_read_data_config(&config,error,sizeof(error)) &&
       read_phase_mode(&phase_mode,error,sizeof(error));
    if (argc!=5 && argc!=7) ok=0;
    else {
        m=cp_positive_int(argv[1]); n=cp_positive_int(argv[2]);
        k=cp_positive_int(argv[3]); reps=cp_positive_int(argv[4]);
        if (m<1 || n<1 || k<1 || reps<1) ok=0;
        if (argc==7) {
            dims[0]=cp_positive_int(argv[5]); dims[1]=cp_positive_int(argv[6]);
            if (dims[0]<1 || dims[1]<1 || (long long)dims[0]*dims[1]!=processes) ok=0;
        } else if (ok) cp_model_grid(m,n,processes,dims);
    }
    /* The automatic choices depend on the sizes of the first block, the largest, so that
     * all the ranks make the same ones. */
    int first_row=0, rows=0, first_column=0, columns=0;
    if (ok) {
        cp_partition(m,dims[0],0,&first_row,&rows);
        cp_partition(n,dims[1],0,&first_column,&columns);
    }
    if (!cp_read_run_config(&run,k,rows,columns,error,sizeof(error))) ok=0;
    MPI_Allreduce(&ok,&all_ok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!all_ok) {
        if (!ok && error[0]) fprintf(stderr,"CP_ERROR: rank %d: %s\n",rank,error);
        if (rank==0) fprintf(stderr,"CP_ERROR: Usage: %s M N k repetitions [Pr Pc]; "
                            "positive decimal integers <= INT_MAX; Pr*Pc=%d\n",argv[0],processes);
        MPI_Finalize(); return EXIT_FAILURE;
    }
    /* Refuse rank-dependent CLI/environment data before any grid collective. */
    int settings[16]={m,n,k,reps,dims[0],dims[1],(int)config.dataset,phase_mode,
                      run.ops->id,(int)run.options.alloc,run.options.k2_rows,run.options.j_block,run.parallel_init,run.options.gpu_block,run.options.gpu_pad,run.reduce_always}, root_settings[16];
    memcpy(root_settings,settings,sizeof(settings));
    uint64_t root_seed=config.seed;
    MPI_Bcast(root_settings,16,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&root_seed,1,MPI_UINT64_T,0,MPI_COMM_WORLD);
    ok=!memcmp(root_settings,settings,sizeof(settings)) && root_seed==config.seed;
    MPI_Allreduce(&ok,&all_ok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if (!all_ok) {
        if (rank==0) fprintf(stderr,"CP_ERROR: CLI and every CP_ setting must match on all MPI ranks\n");
        MPI_Finalize(); return EXIT_FAILURE;
    }
    cp_dist dist;
    if (!cp_dist_create(&dist,MPI_COMM_WORLD,dims,m,n,k)) {
        fprintf(stderr,"CP_ERROR: rank %d: local MPI count exceeds INT_MAX\n",rank);
        MPI_Abort(dist.grid,2); return EXIT_FAILURE;
    }
    const MPI_Comm grid=dist.grid;
    const int grid_rank=dist.grid_rank, on_y_column=dist.my_col==0;
    const int m0=dist.m0, mloc=dist.mloc, n0=dist.n0, nloc=dist.nloc, ycount=dist.ycount;
    double *a=cp_alloc_matrix((size_t)mloc,(size_t)nloc,run.options.alloc);
    double *x=cp_alloc_matrix((size_t)nloc,(size_t)k,run.options.alloc);
    double *y=cp_alloc_matrix((size_t)mloc,(size_t)k,run.options.alloc);
    if (!a || !x || !y) {
        fprintf(stderr,"CP_ERROR: rank %d: allocation failed or dimensions exceed addressable size\n",rank);
        MPI_Abort(grid,2); return EXIT_FAILURE;
    }
    /* Fix dynamic team resizing so this actual team size describes kernels. */
    omp_set_dynamic(0);
    cp_fill_a_for_run(a,mloc,nloc,m0,n0,&config,run.parallel_init);
    if (dist.my_row==0) cp_fill_x(x,nloc,k,n0,&config);
    int threads=1;
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }
    int threads_min,threads_max;
    MPI_Allreduce(&threads,&threads_min,1,MPI_INT,MPI_MIN,grid);
    MPI_Allreduce(&threads,&threads_max,1,MPI_INT,MPI_MAX,grid);
    int support_min,support_max;
    MPI_Allreduce(&provided,&support_min,1,MPI_INT,MPI_MIN,grid);
    MPI_Allreduce(&provided,&support_max,1,MPI_INT,MPI_MAX,grid);
    /* Preprocessing of the local kernel, outside the measured time. */
    MPI_Barrier(grid);
    const double prepare_start=MPI_Wtime();
    const int prepared=cp_dist_prepare(&dist,a,&run);
    const double prepare_local=MPI_Wtime()-prepare_start;
    if (!prepared) {
        fprintf(stderr,"CP_ERROR: rank %d: kernel preparation failed\n",rank);
        MPI_Abort(grid,2); return EXIT_FAILURE;
    }
    double prepare_max;
    MPI_Allreduce(&prepare_local,&prepare_max,1,MPI_DOUBLE,MPI_MAX,grid);
    if (!run.ops->keeps_a) { free(a); a=NULL; }
    cp_dist_product(&dist,x,y);
    cp_validation local={0};
    if (on_y_column) cp_validate_block(y,m,n,k,m0,mloc,&config,&local);
    MPI_Barrier(grid);
    const double moved_before=cp_dist_transfer_s(&dist);
    double start=MPI_Wtime();
    for (int rep=0;rep<reps;++rep) cp_dist_product(&dist,x,y);
    double moved=cp_dist_transfer_s(&dist)-moved_before;
    double elapsed=MPI_Wtime()-start-moved, max_elapsed, max_moved;
    MPI_Allreduce(&elapsed,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,grid);
    MPI_Allreduce(&moved,&max_moved,1,MPI_DOUBLE,MPI_MAX,grid);
    if (on_y_column) cp_validate_block(y,m,n,k,m0,mloc,&config,&local);
    /* Diagnostic batch, after and separate from the ordinary measurement. */
    double *ph=NULL,*ph_max=NULL,*ph_scratch=NULL,ph_max_elapsed=0.0;
    if (phase_mode!=PH_OFF) {
        int ph_count;
        ok=cp_int_count((size_t)reps,(size_t)CP_PH_FIELDS,&ph_count);
        if (ok) {
            ph=cp_calloc_matrix((size_t)reps,(size_t)CP_PH_FIELDS);
            ph_scratch=cp_calloc_matrix((size_t)reps,1);
            if (grid_rank==0) ph_max=cp_calloc_matrix((size_t)reps,(size_t)CP_PH_FIELDS);
            ok=ph && ph_scratch && (grid_rank!=0 || ph_max);
        }
        MPI_Allreduce(&ok,&all_ok,1,MPI_INT,MPI_MIN,grid);
        if (!all_ok) {
            if (grid_rank==0) fprintf(stderr,"CP_ERROR: phase timing buffers unavailable\n");
            MPI_Abort(grid,2); return EXIT_FAILURE;
        }
        MPI_Barrier(grid);
        double ph_start=MPI_Wtime();
        for (int rep=0;rep<reps;++rep)
            cp_dist_product_phases(&dist,x,y,phase_mode==PH_SYNC,ph+(size_t)rep*CP_PH_FIELDS);
        double ph_elapsed=MPI_Wtime()-ph_start;
        MPI_Allreduce(&ph_elapsed,&ph_max_elapsed,1,MPI_DOUBLE,MPI_MAX,grid);
        /* Slowest rank for each repetition and field (not a critical path sum). */
        MPI_Reduce(ph,ph_max,ph_count,MPI_DOUBLE,MPI_MAX,0,grid);
        if (on_y_column) cp_validate_block(y,m,n,k,m0,mloc,&config,&local);
    }
    cp_validation global={0};
    MPI_Allreduce(&local.failed,&global.failed,1,MPI_INT,MPI_MAX,grid);
    MPI_Allreduce(&local.nonfinite,&global.nonfinite,1,MPI_INT,MPI_MAX,grid);
    MPI_Allreduce(&local.checked,&global.checked,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,grid);
    MPI_Allreduce(&local.max_abs_error,&global.max_abs_error,1,MPI_LONG_DOUBLE,MPI_MAX,grid);
    MPI_Allreduce(&local.max_scaled_error,&global.max_scaled_error,1,MPI_LONG_DOUBLE,MPI_MAX,grid);
    long double local_checksum=0.0L,checksum=0.0L;
    if (on_y_column) for (int q=0;q<ycount;++q) local_checksum+=y[q];
    MPI_Reduce(&local_checksum,&checksum,1,MPI_LONG_DOUBLE,MPI_SUM,0,grid);
    /* Where the pages ended up, after the measured part; zeros if the system does not say. */
    long long numa_mine[3]={0,0,0}, numa_all[3]={0,0,0};
    (void)cp_numa_memory_kb(numa_mine);
    MPI_Reduce(numa_mine,numa_all,3,MPI_LONG_LONG,MPI_SUM,0,grid);
    double avg=max_elapsed/reps;
    int timing_valid=isfinite(avg) && avg>0.0;
    if (grid_rank==0) {
        if (!timing_valid) fprintf(stderr,"CP_ERROR: Nonpositive or nonfinite measured duration\n");
        if (global.failed) fprintf(stderr,"CP_ERROR: Numerical validation failed\n");
        const char *status=global.failed ? "FAIL" :
                           cp_full_validation(m,n,k) ? "PASS_FULL" : "PASS_SAMPLED";
        printf("MPI2D_OMP M=%d N=%d k=%d p=%d grid=%dx%d threads=%d "
               "threads_min=%d threads_max=%d reps=%d dataset=%s seed=%" PRIu64
               " avg_s=%.12g GFLOPS=%.8g checksum=%.17Le validation=%s "
               "max_scaled_error=%.8Le max_abs_error=%.8Le checked=%llu nonfinite=%d "
               "DBL_MANT_DIG=%d LDBL_MANT_DIG=%d thread_requested=funneled "
               "thread_support=%s thread_support_min=%s thread_support_max=%s "
               "kernel=mpi2d_omp timing_scope=bcast_kernel_reduce phase_timing=%s "
               "local_kernel=%s alloc=%s k2_rows=%d j_block=%d prepare_s=%.6g init=%s "
               "numa_kb_node0=%lld numa_kb_node1=%lld numa_kb_main_node=%lld transfer_s=%.6g gpu_block=%d gpu_units=%d gpu_pad=%d reduce=%s\n",
               m,n,k,processes,dims[0],dims[1],threads,threads_min,threads_max,reps,
               cp_dataset_name(config.dataset),config.seed,avg,
               timing_valid ? 2.0*(double)m*n*k/(avg*1e9) : 0.0,checksum,status,
               global.max_scaled_error,global.max_abs_error,global.checked,global.nonfinite,
               DBL_MANT_DIG,LDBL_MANT_DIG,thread_support_name(provided),
               thread_support_name(support_min),thread_support_name(support_max),
               phase_mode_names[phase_mode],run.ops->name,cp_alloc_name(run.options.alloc),
               run.options.k2_rows,run.options.j_block,prepare_max,
               run.parallel_init ? "parallel" : "main",numa_all[0],numa_all[1],numa_all[2],max_moved/reps,run.options.gpu_block,run.gpu_units,run.options.gpu_pad,dist.direct ? "skipped" : "mpi");
    }
    if (phase_mode!=PH_OFF) {
        double mine[4*CP_PH_FIELDS], *all=NULL;
        int shape[4]={dist.my_row,dist.my_col,mloc,nloc}, *shapes=NULL;
        for (int f=0;f<CP_PH_FIELDS;++f) phase_stats(ph,reps,f,ph_scratch,mine+4*f);
        if (grid_rank==0) {
            all=malloc(sizeof(double)*4*CP_PH_FIELDS*(size_t)processes);
            shapes=malloc(sizeof(int)*4*(size_t)processes);
        }
        MPI_Gather(mine,4*CP_PH_FIELDS,MPI_DOUBLE,all,4*CP_PH_FIELDS,MPI_DOUBLE,0,grid);
        MPI_Gather(shape,4,MPI_INT,shapes,4,MPI_INT,0,grid);
        if (grid_rank==0 && all && shapes) {
            static const char *const stat_names[4]={"mean","median","min","max"};
            for (int r=0;r<processes;++r) {
                printf("PHASE_RANK ph_mode=%s ph_rank=%d ph_row=%d ph_col=%d ph_mloc=%d ph_nloc=%d ph_reps=%d",
                       phase_mode_names[phase_mode],r,shapes[4*r],shapes[4*r+1],
                       shapes[4*r+2],shapes[4*r+3],reps);
                for (int f=0;f<CP_PH_FIELDS;++f) for (int s=0;s<4;++s)
                    printf(" ph_%s_%s_s=%.9g",phase_field_names[f],stat_names[s],
                           all[(size_t)r*4*CP_PH_FIELDS+4*f+s]);
                printf("\n");
            }
            double slow[4*CP_PH_FIELDS];
            for (int f=0;f<CP_PH_FIELDS;++f) phase_stats(ph_max,reps,f,ph_scratch,slow+4*f);
            printf("PHASE_SUMMARY ph_mode=%s ph_ranks=%d ph_reps=%d ph_batch_avg_s=%.12g "
                   "ph_ordinary_avg_s=%.12g ph_batch_over_ordinary=%.6f",
                   phase_mode_names[phase_mode],processes,reps,ph_max_elapsed/reps,avg,
                   (ph_max_elapsed/reps)/avg);
            for (int f=0;f<CP_PH_FIELDS;++f)
                printf(" ph_slowest_%s_mean_s=%.9g ph_slowest_%s_median_s=%.9g",
                       phase_field_names[f],slow[4*f],phase_field_names[f],slow[4*f+1]);
            printf("\n");
        } else if (grid_rank==0) {
            fprintf(stderr,"CP_ERROR: phase timing gather buffers unavailable\n");
        }
        free(all); free(shapes);
    }
    free(ph); free(ph_max); free(ph_scratch);
    free(a); free(x); free(y);
    cp_dist_free(&dist);
    MPI_Finalize();
    return global.failed || !timing_valid ? EXIT_FAILURE : EXIT_SUCCESS;
}
