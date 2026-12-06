#define _GNU_SOURCE
#include "common.h"
#include "kernels.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__)
#define BLOCKED_KERNELS 1
#else
#define BLOCKED_KERNELS 0
#endif

#define REQUIRE(condition) do { if (!(condition)) { \
    fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#condition); exit(1); \
} } while (0)

static void test_sizes_and_options(void) {
    size_t count=17;
    int icount=17;
    REQUIRE(!cp_size_product(SIZE_MAX,2,&count));
    REQUIRE(cp_size_product(0,SIZE_MAX,&count) && count==0);
    REQUIRE(cp_int_count(INT_MAX,1,&icount) && icount==INT_MAX);
    REQUIRE(!cp_int_count((size_t)INT_MAX,2,&icount));
    REQUIRE(!cp_calloc_matrix(SIZE_MAX,2));
    REQUIRE(!cp_calloc_matrix(SIZE_MAX/sizeof(double)+1,1));
    void *empty=cp_calloc_matrix(0,7); REQUIRE(empty); free(empty);
    REQUIRE(cp_positive_int("1")==1 && cp_positive_int("2147483647")==INT_MAX);
    const char *invalid[]={"","0","-1","+1"," 1","1 ","3x","2147483648"};
    for (size_t i=0;i<sizeof(invalid)/sizeof(*invalid);++i)
        REQUIRE(cp_positive_int(invalid[i])<0);
    cp_data_config config;
    char error[160];
    unsetenv("CP_DATA"); unsetenv("CP_SEED");
    REQUIRE(cp_read_data_config(&config,error,sizeof(error)));
    REQUIRE(config.dataset==CP_LEGACY && config.seed==0);
    setenv("CP_DATA","random",1); setenv("CP_SEED","18446744073709551615",1);
    REQUIRE(cp_read_data_config(&config,error,sizeof(error)) && config.seed==UINT64_MAX);
    const char *badseeds[]={"-1","+1","","1.5"," 4","18446744073709551616"};
    for (size_t i=0;i<sizeof(badseeds)/sizeof(*badseeds);++i) {
        setenv("CP_SEED",badseeds[i],1);
        REQUIRE(!cp_read_data_config(&config,error,sizeof(error)));
    }
    unsetenv("CP_SEED"); setenv("CP_DATA","Random",1);
    REQUIRE(!cp_read_data_config(&config,error,sizeof(error)));
    unsetenv("CP_DATA");
    const int sizes[]={1,2,13,INT_MAX};
    for (size_t s=0;s<sizeof(sizes)/sizeof(*sizes);++s) for(int parts=1;parts<=8;++parts) {
        int end=0;
        for (int coord=0;coord<parts;++coord) {
            int start,local;
            cp_partition(sizes[s],parts,coord,&start,&local);
            REQUIRE(start==end && local>=0); end=start+local;
        }
        REQUIRE(end==sizes[s]);
    }
}

static void test_checker(void) {
    cp_validation v={0};
    cp_check_value(0,0,0,1,&v); REQUIRE(!v.failed && v.checked==1);
    cp_check_value(1,0,0,1,&v); REQUIRE(v.failed && v.max_scaled_error>1);
    const double bad[]={NAN,INFINITY,-INFINITY};
    for (size_t i=0;i<sizeof(bad)/sizeof(*bad);++i) {
        v=(cp_validation){0}; cp_check_value(bad[i],1,1,4,&v);
        REQUIRE(v.failed && v.nonfinite);
        v=(cp_validation){0}; cp_check_value(1,bad[i],1,4,&v);
        REQUIRE(v.failed && v.nonfinite);
        v=(cp_validation){0}; cp_check_value(1,1,bad[i],4,&v);
        REQUIRE(v.failed && v.nonfinite);
    }
    /* Near-zero answers are judged against the sum of absolute terms. */
    v=(cp_validation){0}; cp_check_value(1e-13,0,2,1024,&v); REQUIRE(!v.failed);
    v=(cp_validation){0}; cp_check_value(1e-4,0,2,1024,&v); REQUIRE(v.failed);
    long double tolerance=cp_error_tolerance(1024,2);
    v=(cp_validation){0}; cp_check_value((double)(tolerance/2),0,2,1024,&v);
    REQUIRE(!v.failed && v.max_scaled_error<1);
    v=(cp_validation){0}; cp_check_value((double)(tolerance*2),0,2,1024,&v);
    REQUIRE(v.failed && v.max_scaled_error>1);
    REQUIRE(isfinite(cp_error_tolerance(INT_MAX,LDBL_MAX)));
    REQUIRE(cp_error_tolerance(INT_MAX,0)>0);
    REQUIRE(cp_full_validation(1000,1000,20));
    REQUIRE(!cp_full_validation(1001,1000,20));
    /* index 1 is outside the 64 reference samples: full finite scan must fail. */
    int m=100001,n=101,k=2;
    double *y=cp_calloc_matrix((size_t)m,(size_t)k); REQUIRE(y);
    cp_data_config config={CP_ZERO,9};
    v=(cp_validation){0}; cp_validate_block(y,m,n,k,0,m,&config,&v);
    REQUIRE(!v.failed && v.checked==64);
    /* A distributed validation must cover the same global samples exactly once. */
    v=(cp_validation){0};
    for (int coord=0;coord<7;++coord) {
        int start,count;
        cp_partition(m,7,coord,&start,&count);
        cp_validate_block(y+(size_t)start*k,m,n,k,start,count,&config,&v);
    }
    REQUIRE(!v.failed && v.checked==64);
    cp_validate_block(y,m,n,k,m,0,&config,&v);
    REQUIRE(!v.failed && v.checked==64);
    for (size_t i=0;i<sizeof(bad)/sizeof(*bad);++i) {
        y[1]=bad[i];
        v=(cp_validation){0}; cp_validate_block(y,m,n,k,0,m,&config,&v);
        REQUIRE(v.failed && v.nonfinite && v.checked==64);
    }
    y[1]=0; y[0]=1;
    v=(cp_validation){0}; cp_validate_block(y,m,n,k,0,m,&config,&v);
    REQUIRE(v.failed && !v.nonfinite);
    free(y);
}

static void test_arbitrary_kernel(void) {
    const int m=3,n=5,k=7;
    double a[15],x[35],serial[21],parallel[21];
    for(int i=0;i<m*n;++i) a[i]=(double)(i%11-5)/7.0;
    for(int i=0;i<n*k;++i) x[i]=(double)(i%17-8)/11.0;
    cp_kernel_serial(a,x,serial,m,n,k); cp_kernel_omp(a,x,parallel,m,n,k);
    cp_validation v={0};
    for(int i=0;i<m;++i) for(int t=0;t<k;++t) {
        long double ref=0,abs_sum=0;
        for(int j=0;j<n;++j) {
            long double term=(long double)a[i*n+j]*x[j*k+t];
            ref+=term; abs_sum+=fabsl(term);
        }
        cp_check_value(serial[i*k+t],ref,abs_sum,n,&v);
        cp_check_value(parallel[i*k+t],ref,abs_sum,n,&v);
    }
    REQUIRE(!v.failed);
    double dummy=123.0;
    cp_kernel_omp(&dummy,&dummy,&dummy,0,5,7); REQUIRE(dummy==123.0);
    cp_kernel_serial(&dummy,&dummy,&dummy,0,5,7); REQUIRE(dummy==123.0);
    cp_kernel_omp(a,x,parallel,m,0,k);
    cp_kernel_serial(a,x,serial,m,0,k);
    for(int i=0;i<m*k;++i) REQUIRE(parallel[i]==0 && serial[i]==0);
}

static unsigned int test_partitions_and_data(void) {
    const int ms[]={1,3,13}, ns[]={1,2,11}, ks[]={1,3,6,8,20,32,33};
    unsigned int cases=0;
    for(int data=CP_LEGACY;data<=CP_CANCELLATION;++data)
    for(int mi=0;mi<3;++mi) for(int ni=0;ni<3;++ni) for(int ki=0;ki<7;++ki)
    for(int pr=1;pr<=4;++pr) for(int pc=1;pc<=4;++pc) {
        int m=ms[mi],n=ns[ni],k=ks[ki];
        cp_data_config config={(cp_dataset)data,UINT64_C(0xabcdef0012345678)};
        double *sum=cp_calloc_matrix((size_t)m,(size_t)k); REQUIRE(sum);
        for(int ri=0;ri<pr;++ri) for(int ci=0;ci<pc;++ci) {
            int m0,ml,n0,nl;
            cp_partition(m,pr,ri,&m0,&ml); cp_partition(n,pc,ci,&n0,&nl);
            double *a=cp_calloc_matrix((size_t)ml,(size_t)nl);
            double *x=cp_calloc_matrix((size_t)nl,(size_t)k);
            double *z=cp_calloc_matrix((size_t)ml,(size_t)k);
            REQUIRE(a && x && z);
            cp_fill_a(a,ml,nl,m0,n0,&config); cp_fill_x(x,nl,k,n0,&config);
            cp_kernel_omp(a,x,z,ml,nl,k);
            for(int i=0;i<ml;++i) for(int t=0;t<k;++t) sum[(size_t)(m0+i)*k+t]+=z[(size_t)i*k+t];
            free(a); free(x); free(z);
        }
        cp_validation v={0}; cp_validate_block(sum,m,n,k,0,m,&config,&v);
        REQUIRE(!v.failed && v.checked==(unsigned long long)m*k);
        free(sum); ++cases;
    }
    cp_data_config first={CP_RANDOM,0}, second={CP_RANDOM,1};
    REQUIRE(cp_matrix_value(&first,7,9)!=cp_matrix_value(&second,7,9));
    REQUIRE(cp_multivector_value(&first,9,3)!=cp_multivector_value(&second,9,3));
    return cases;
}

static void test_allocation_and_run_config(void) {
    double *p=cp_alloc_matrix(3,5,CP_ALLOC_A64);
    REQUIRE(p && (uintptr_t)p%64==0); free(p);
    p=cp_alloc_matrix(3,5,CP_ALLOC_A2M);
    REQUIRE(p && (uintptr_t)p%64==0); free(p);
    p=cp_alloc_matrix(1024,1024,CP_ALLOC_A2M);
    REQUIRE(p && (uintptr_t)p%(2u<<20)==0); free(p);
    p=cp_alloc_matrix(0,7,CP_ALLOC_A64); REQUIRE(p); free(p);
    p=cp_alloc_matrix(4,4,CP_ALLOC_LEGACY);
    REQUIRE(p); for(int i=0;i<16;++i) REQUIRE(p[i]==0.0); free(p);
    REQUIRE(!cp_alloc_matrix(SIZE_MAX,2,CP_ALLOC_A64));
    REQUIRE(!cp_alloc_matrix(SIZE_MAX/sizeof(double)+1,1,CP_ALLOC_A2M));
    cp_run_config run;
    char error[160];
    unsetenv("CP_KERNEL"); unsetenv("CP_ALLOC"); unsetenv("CP_K2_ROWS"); unsetenv("CP_JBLOCK");
    /* The default is the automatic choice with aligned buffers and automatic cache blocks. */
    const struct { int k, columns; const char *name; } choices[]={
        {1,100,"k3f"},{3,100,"k3f"},{5,100,"k3f"},{6,100,"k3f"},{7,100,"k3f"},{3,CP_AUTO_K3_COLUMNS,"k3f"},{6,INT_MAX,"k3f"},
        {4,100,"k2f"},{8,100,"k2f"},{20,100,"k2f"},{32,100,"k2f"},{8,CP_AUTO_K3_COLUMNS-1,"k2f"},{32,CP_AUTO_K3_COLUMNS-1,"k2f"},
        {4,CP_AUTO_K3_COLUMNS,"k3f"},{8,CP_AUTO_K3_COLUMNS,"k3f"},{32,8192,"k3f"},{20,INT_MAX,"k3f"}};
    for (size_t i=0;i<sizeof(choices)/sizeof(*choices);++i) {
        const char *expected=BLOCKED_KERNELS ? choices[i].name : "k1";
        REQUIRE(cp_read_run_config(&run,choices[i].k,1,choices[i].columns,error,sizeof(error)));
        REQUIRE(!strcmp(run.ops->name,expected) && run.options.alloc==CP_ALLOC_A64 && run.options.k2_rows==6 &&
                run.options.j_block==(BLOCKED_KERNELS ? cp_auto_j_block(choices[i].k) : 0));
        setenv("CP_KERNEL","auto",1);
        REQUIRE(cp_read_run_config(&run,choices[i].k,1,choices[i].columns,error,sizeof(error)) && !strcmp(run.ops->name,expected));
        REQUIRE(cp_kernel_auto(choices[i].k,choices[i].columns)==run.ops);
        unsetenv("CP_KERNEL");
    }
    const char *names[]={"k1","k1f","k2m","k2f","k3m","k3f"};
    for (int i=0;i<(BLOCKED_KERNELS ? 6 : 2);++i) {
        setenv("CP_KERNEL",names[i],1);
        REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && !strcmp(run.ops->name,names[i]) && run.ops->id==i);
        REQUIRE(run.options.j_block==0); /* a named kernel has no blocks unless they are asked for */
    }
    setenv("CP_KERNEL","K3F",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    REQUIRE(cp_auto_j_block(32)>=1 && cp_auto_j_block(3)>cp_auto_j_block(32) && cp_auto_j_block(INT_MAX)>=1);
    long l2=sysconf(_SC_LEVEL2_CACHE_SIZE);
    if (l2<=0) l2=1L<<20;
    const int block_k[]={3,6,8,20,32};
    for (int i=0;i<5;++i) REQUIRE(cp_auto_j_block(block_k[i])==(int)(l2/8*3/(8*(block_k[i]+12))));
#if BLOCKED_KERNELS
    setenv("CP_KERNEL","k2f",1); setenv("CP_K2_ROWS","3",1);
    REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.options.k2_rows==3);
    const char *badrows[]={"0","7","x","-1"};
    for (int i=0;i<4;++i) { setenv("CP_K2_ROWS",badrows[i],1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error))); }
    setenv("CP_KERNEL","k3f",1); setenv("CP_K2_ROWS","3",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    setenv("CP_KERNEL","auto",1); REQUIRE(!cp_read_run_config(&run,8,1,100,error,sizeof(error)));
    unsetenv("CP_K2_ROWS");
    setenv("CP_KERNEL","k3f",1);
    setenv("CP_JBLOCK","off",1); REQUIRE(cp_read_run_config(&run,32,1,100,error,sizeof(error)) && run.options.j_block==0);
    setenv("CP_JBLOCK","128",1); REQUIRE(cp_read_run_config(&run,32,1,100,error,sizeof(error)) && run.options.j_block==128);
    setenv("CP_JBLOCK","auto",1); REQUIRE(cp_read_run_config(&run,32,1,100,error,sizeof(error)) && run.options.j_block==cp_auto_j_block(32));
    const char *badblocks[]={"0","-1","x","1.5","2147483648"};
    for (int i=0;i<5;++i) { setenv("CP_JBLOCK",badblocks[i],1); REQUIRE(!cp_read_run_config(&run,32,1,100,error,sizeof(error))); }
    setenv("CP_KERNEL","auto",1);
    setenv("CP_JBLOCK","off",1); REQUIRE(cp_read_run_config(&run,32,1,100,error,sizeof(error)) && run.options.j_block==0);
    setenv("CP_JBLOCK","128",1); REQUIRE(cp_read_run_config(&run,32,1,100,error,sizeof(error)) && run.options.j_block==128);
    setenv("CP_KERNEL","k1",1); setenv("CP_JBLOCK","64",1); REQUIRE(!cp_read_run_config(&run,32,1,100,error,sizeof(error)));
#else
    setenv("CP_JBLOCK","64",1); unsetenv("CP_KERNEL");
    REQUIRE(cp_read_run_config(&run,32,1,100,error,sizeof(error)) && !strcmp(run.ops->name,"k1") && run.options.j_block==0);
#endif
    unsetenv("CP_JBLOCK"); unsetenv("CP_KERNEL");
    setenv("CP_ALLOC","a128",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    setenv("CP_ALLOC","a2m",1); REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.options.alloc==CP_ALLOC_A2M);
    unsetenv("CP_ALLOC");
    REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.parallel_init==1);
    setenv("CP_KERNEL","k1",1); REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.parallel_init==0);
    unsetenv("CP_KERNEL");
    setenv("CP_INIT","main",1); REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.parallel_init==0);
    setenv("CP_INIT","parallel",1); REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.parallel_init==1);
    setenv("CP_INIT","both",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    unsetenv("CP_INIT");
    /* Only the GPU kernels have blocks of threads. */
    setenv("CP_GPU_BLOCK","64",1);
    REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    setenv("CP_KERNEL","k1",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    unsetenv("CP_KERNEL"); unsetenv("CP_GPU_BLOCK");
    REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.options.gpu_block==0 && run.gpu_units==0);
    /* The empty rows of the copy of A exist only in g3: never on the CPU. */
    REQUIRE(run.options.gpu_pad==0);
    setenv("CP_GPU_PAD","8",1);
    REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    setenv("CP_KERNEL","k1",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    unsetenv("CP_KERNEL"); unsetenv("CP_GPU_PAD");
    /* A row of one process is summed with MPI_Reduce only when the diagnostic asks for it. */
    REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.reduce_always==0);
    setenv("CP_REDUCE","always",1); REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.reduce_always==1);
    setenv("CP_REDUCE","auto",1); REQUIRE(cp_read_run_config(&run,3,1,100,error,sizeof(error)) && run.reduce_always==0);
    setenv("CP_REDUCE","never",1); REQUIRE(!cp_read_run_config(&run,3,1,100,error,sizeof(error)));
    unsetenv("CP_REDUCE");
    /* The grid that moves the least data: m, n, processes, expected rows and columns. Many
     * columns of A ask for columns of processes; with equal amounts the rows are fewer. */
    const int grids[][5]={{4096,4096,20,4,5},{12288,4096,20,10,2},{4096,8192,20,4,5},{13,11,2,2,1},{13,11,4,2,2},
                          {5,40,4,1,4},{40,5,4,4,1},{12,12,2,1,2},{7,9,1,1,1},{100,1,6,6,1},{1,100,6,1,6},{9,9,7,1,7},
                          {2000000000,2000000000,16,4,4}};
    for (size_t i=0;i<sizeof(grids)/sizeof(*grids);++i) {
        int dims[2]={0,0};
        cp_model_grid(grids[i][0],grids[i][1],grids[i][2],dims);
        REQUIRE(dims[0]==grids[i][3] && dims[1]==grids[i][4]);
    }
    /* The threads per block of g3: at least 64, one block per unit up to 512 threads, then
     * multiples of the units. rows, units, expected. */
    const int gpu_blocks[][3]={{0,48,64},{1,48,64},{3024,48,64},{3025,48,64},{3073,48,65},{4096,48,86},{8192,48,171},
                               {16384,48,342},{24576,48,512},{24577,48,257},{32768,48,342},{49152,48,512},{49153,48,342},
                               {100,5,64},{320,5,64},{321,5,65},{2560,5,512},{2561,5,257},{4096,5,410},{513,1,257}};
    for (size_t i=0;i<sizeof(gpu_blocks)/sizeof(*gpu_blocks);++i)
        REQUIRE(cp_auto_gpu_block(gpu_blocks[i][0],gpu_blocks[i][1])==gpu_blocks[i][2]);
    /* Who writes A first must not change a single value. */
    const cp_data_config data={CP_RANDOM,42};
    double serial_a[35], main_a[35], team_a[35];
    cp_fill_a(serial_a,7,5,3,9,&data);
    cp_fill_a_for_run(main_a,7,5,3,9,&data,0); cp_fill_a_for_run(team_a,7,5,3,9,&data,1);
    REQUIRE(!memcmp(serial_a,main_a,sizeof(serial_a)) && !memcmp(serial_a,team_a,sizeof(serial_a)));
    /* The report must see memory that is really written, in KiB. */
    long long before[3]={-1,-1,-1}, after[3]={-1,-1,-1};
    if (cp_numa_memory_kb(before)) {
        enum { MIB=32 };
        /* volatile: the writes must really happen before the report is read. */
        volatile char *block=malloc((size_t)MIB<<20);
        REQUIRE(block);
        for (size_t i=0;i<(size_t)MIB<<20;i+=4096) block[i]=1;
        REQUIRE(cp_numa_memory_kb(after));
        const long long grown=after[0]+after[1]-before[0]-before[1];
        REQUIRE(grown>=(MIB-2)*1024 && grown<=2*MIB*1024 && after[2]>=0 && after[2]<=after[0]+after[1]);
        free((void *)block);
    }
}

/* Every kernel against K1, on shapes around the block sizes. Output is poisoned
 * with NaN and guarded on both sides, so an element not written or written out
 * of bounds is caught even without sanitizers. */
static unsigned int test_kernels(void) {
    enum { GUARD=64 };
    const int ms[]={1,2,5,6,7,11,12,13,24,25,37}, ns[]={1,2,3,7,16,41};
    const int ks[]={1,2,3,4,5,6,7,8,9,10,11,12,13,15,16,19,20,31,32,33};
    const char *names[]={"k1f","k2m","k2f","k3m","k3f"};
    const size_t name_count=BLOCKED_KERNELS ? 5 : 1;
    const int j_blocks[]={0,1,3,16,64};
    const cp_alloc_policy allocs[]={CP_ALLOC_LEGACY,CP_ALLOC_A64,CP_ALLOC_A2M};
    unsigned int cases=0;
    for (size_t mi=0;mi<sizeof(ms)/sizeof(*ms);++mi) for (size_t ni=0;ni<sizeof(ns)/sizeof(*ns);++ni)
    for (size_t ki=0;ki<sizeof(ks)/sizeof(*ks);++ki) {
        const int m=ms[mi], n=ns[ni], k=ks[ki];
        const size_t ysize=(size_t)m*k;
        double *a=cp_alloc_matrix((size_t)m,(size_t)n,CP_ALLOC_A64);
        double *x=cp_alloc_matrix((size_t)n,(size_t)k,CP_ALLOC_A64);
        double *reference=cp_alloc_matrix(ysize,1,CP_ALLOC_A64);
        double *guarded=cp_alloc_matrix(ysize+2*GUARD,1,CP_ALLOC_A64);
        double *unblocked=cp_alloc_matrix(ysize,1,CP_ALLOC_A64);
        REQUIRE(a && x && reference && guarded && unblocked);
        cp_data_config data={CP_RANDOM,UINT64_C(77)};
        cp_fill_a(a,m,n,0,0,&data); cp_fill_x(x,n,k,0,&data);
        cp_kernel_serial(a,x,reference,m,n,k);
        double *a_copy=malloc((size_t)m*n*sizeof(double)), *x_copy=malloc((size_t)n*k*sizeof(double));
        REQUIRE(a_copy && x_copy);
        memcpy(a_copy,a,(size_t)m*n*sizeof(double)); memcpy(x_copy,x,(size_t)n*k*sizeof(double));
        double *y=guarded+GUARD;
        for (int thr=1;thr<=3;++thr) for (size_t v=0;v<name_count;++v) {
            const int k2=!strncmp(names[v],"k2",2), k1=!strncmp(names[v],"k1",2);
            const size_t block_count=k1 ? 1 : sizeof(j_blocks)/sizeof(*j_blocks);
            for (int rows=k2 ? 1 : 6;rows<=6;++rows) for (size_t jb=0;jb<block_count;++jb) {
                omp_set_num_threads(thr);
                const cp_kernel_ops *ops=cp_kernel_find(names[v]);
                REQUIRE(ops);
                cp_kernel_options options={allocs[(cases+rows)%3],rows,j_blocks[jb],0,0};
                void *state=ops->prepare(a,m,n,k,&options);
                REQUIRE(state);
                for (int pass=0;pass<2;++pass) {
                    for (size_t q=0;q<ysize+2*GUARD;++q) guarded[q]=NAN;
                    for (int q=0;q<GUARD;++q) { guarded[q]=-7.0; guarded[ysize+GUARD+q]=-7.0; }
                    ops->run(state,x,y);
                    for (int q=0;q<GUARD;++q) REQUIRE(guarded[q]==-7.0 && guarded[ysize+GUARD+q]==-7.0);
                    const int fma=names[v][strlen(names[v])-1]=='f';
                    cp_validation check={0};
                    for (int i=0;i<m;++i) for (int t=0;t<k;++t) {
                        const double value=y[(size_t)i*k+t], expected=reference[(size_t)i*k+t];
                        if (!fma) REQUIRE(!memcmp(&value,&expected,sizeof(double)));
                        long double ref=0,abs_sum=0;
                        for (int j=0;j<n;++j) {
                            long double term=(long double)a[(size_t)i*n+j]*x[(size_t)j*k+t];
                            ref+=term; abs_sum+=fabsl(term);
                        }
                        cp_check_value(value,ref,abs_sum,n,&check);
                    }
                    REQUIRE(!check.failed);
                    /* Cache blocks change the order of the memory accesses, never of the sums. */
                    if (jb==0) memcpy(unblocked,y,ysize*sizeof(double));
                    else REQUIRE(!memcmp(unblocked,y,ysize*sizeof(double)));
                }
                ops->release(state);
                ++cases;
            }
        }
        REQUIRE(!memcmp(a,a_copy,(size_t)m*n*sizeof(double)) && !memcmp(x,x_copy,(size_t)n*k*sizeof(double)));
        free(a); free(x); free(reference); free(guarded); free(unblocked); free(a_copy); free(x_copy);
    }
    /* Empty local blocks: nothing to write when m=0, all zeros when n=0. */
    double a[4]={1,2,3,4}, x[4]={1,2,3,4}, y[8];
    const char *all[]={"k1","k1f","k2m","k2f","k3m","k3f"};
    for (int v=0;v<(BLOCKED_KERNELS ? 6 : 2);++v) for (int block=0;block<(v<2 ? 1 : 2);++block) {
        const cp_kernel_ops *ops=cp_kernel_find(all[v]);
        cp_kernel_options options={CP_ALLOC_A64,6,3*block,0,0};
        void *state=ops->prepare(a,0,2,3,&options); REQUIRE(state);
        y[0]=5.0; ops->run(state,x,y); REQUIRE(y[0]==5.0); ops->release(state);
        state=ops->prepare(a,3,0,2,&options); REQUIRE(state);
        for (int q=0;q<6;++q) y[q]=5.0;
        ops->run(state,x,y);
        for (int q=0;q<6;++q) REQUIRE(y[q]==0.0);
        ops->release(state);
    }
    omp_set_num_threads(2);
    return cases;
}

int main(void) {
    omp_set_dynamic(0); omp_set_num_threads(2);
    test_sizes_and_options(); test_checker(); test_arbitrary_kernel();
    test_allocation_and_run_config();
    unsigned int cases=test_partitions_and_data();
    unsigned int kernel_cases=test_kernels();
    printf("UNIT_CORE PASS partition_dataset_cases=%u kernel_cases=%u DBL_MANT_DIG=%d LDBL_MANT_DIG=%d\n",
           cases,kernel_cases,DBL_MANT_DIG,LDBL_MANT_DIG);
    return EXIT_SUCCESS;
}
