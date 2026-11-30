#define _GNU_SOURCE
#include "kernels.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

/* The original kernel compiled a second time with FMA contraction (see Makefile). */
void cp_kernel_omp_fma(const double *a, const double *x, double *y, int m, int n, int k);

typedef struct { const double *a; int m, n, k; } k1_state;

static void *k1_prepare(const double *a, int m, int n, int k, const cp_kernel_options *options) {
    (void)options;
    k1_state *state=malloc(sizeof(*state));
    if (state) *state=(k1_state){a,m,n,k};
    return state;
}

static void k1_run(const void *opaque, const double *x, double *y) {
    const k1_state *s=opaque;
    cp_kernel_omp(s->a,x,y,s->m,s->n,s->k);
}

static void k1f_run(const void *opaque, const double *x, double *y) {
    const k1_state *s=opaque;
    cp_kernel_omp_fma(s->a,x,y,s->m,s->n,s->k);
}

static const cp_kernel_ops k1_ops={"k1",0,1,k1_prepare,k1_run,free,NULL};
static const cp_kernel_ops k1f_ops={"k1f",1,1,k1_prepare,k1f_run,free,NULL};

#if defined(__AVX2__) && defined(__FMA__)
extern const cp_kernel_ops cp_k2m_ops, cp_k2f_ops, cp_k3m_ops, cp_k3f_ops;
#endif
#ifdef CP_CUDA
extern const cp_kernel_ops cp_g1_ops, cp_g2_ops, cp_g3_ops, cp_gblas_ops, cp_gblasn_ops, cp_gblasv_ops;
#endif
#ifdef CP_BLAS
extern const cp_kernel_ops cp_blasn_ops, cp_blast_ops;
#endif
static const cp_kernel_ops *const kernels[]={&k1_ops,&k1f_ops,
#if defined(__AVX2__) && defined(__FMA__)
    &cp_k2m_ops,&cp_k2f_ops,&cp_k3m_ops,&cp_k3f_ops,
#endif
#ifdef CP_CUDA
    &cp_g1_ops,&cp_g2_ops,&cp_g3_ops,&cp_gblas_ops,&cp_gblasn_ops,&cp_gblasv_ops,
#endif
#ifdef CP_BLAS
    &cp_blasn_ops,&cp_blast_ops,
#endif
};

const cp_kernel_ops *cp_kernel_find(const char *name) {
    for (size_t i=0;i<sizeof(kernels)/sizeof(*kernels);++i)
        if (!strcmp(name,kernels[i]->name)) return kernels[i];
    return NULL;
}

const cp_kernel_ops *cp_kernel_auto(int k, int columns) {
    const cp_kernel_ops *chosen=cp_kernel_find(k%4==0 && columns<CP_AUTO_K3_COLUMNS ? "k2f" : "k3f");
    return chosen ? chosen : &k1_ops;
}

int cp_auto_j_block(int k) {
    enum { GROUP_ROWS=12 };
    long l2=-1;
#ifdef _SC_LEVEL2_CACHE_SIZE
    l2=sysconf(_SC_LEVEL2_CACHE_SIZE);
#endif
    if (l2<=0) l2=1L<<20; /* the department server */
    const long block=l2/8*3/((long)sizeof(double)*((k>0 ? (long)k : 1L)+GROUP_ROWS));
    return block<1 ? 1 : (block>INT_MAX ? INT_MAX : (int)block);
}

int cp_auto_gpu_block(int rows, int units) {
    enum { MIN_THREADS=64, MAX_THREADS=512 };
    /* Both are rounded up: (rows-1)/d+1 is ceil(rows/d) for rows>=1 and 1 for rows=0. */
    const long long per_unit=((long long)rows-1)/((long long)units*MAX_THREADS)+1;
    const long long threads=((long long)rows-1)/(units*per_unit)+1;
    return threads<MIN_THREADS ? MIN_THREADS : (int)threads;
}

static int is_k2(const cp_kernel_ops *ops) { return !strncmp(ops->name,"k2",2); }
static int is_gpu(const cp_kernel_ops *ops) { return ops->name[0]=='g'; }
/* The library decides by itself how to use the card. */
static int has_gpu_blocks(const cp_kernel_ops *ops) { return is_gpu(ops) && strncmp(ops->name,"gblas",5); }
static int has_blocks(const cp_kernel_ops *ops) { return is_k2(ops) || !strncmp(ops->name,"k3",2); }

int cp_read_run_config(cp_run_config *config, int k, int rows, int columns, char *error, size_t capacity) {
    const char *name=getenv("CP_KERNEL");
    const int automatic=!name || !*name || !strcmp(name,"auto");
    config->ops=automatic ? cp_kernel_auto(k,columns) : cp_kernel_find(name);
    config->options=(cp_kernel_options){CP_ALLOC_A64,6,0,0,0};
    config->parallel_init=automatic;
    config->reduce_always=0;
    if (!config->ops) {
        snprintf(error,capacity,"CP_KERNEL must be auto, k1, k1f, k2m, k2f, k3m, k3f, g1, g2, g3 or a library reference "
                                "(k2 and k3 need AVX2 and FMA, g1 to g3 and gblas* a build with CUDA, "
                                "<name>n and <name>t a build with BLAS=<name>)");
        return 0;
    }
    const char *alloc=getenv("CP_ALLOC");
    if (alloc && *alloc) {
        int found=0;
        for (int value=CP_ALLOC_LEGACY;value<=CP_ALLOC_A2M;++value) {
            if (!strcmp(alloc,cp_alloc_name((cp_alloc_policy)value))) {
                config->options.alloc=(cp_alloc_policy)value; found=1;
            }
        }
        if (!found) {
            snprintf(error,capacity,"CP_ALLOC must be legacy, a64 or a2m");
            return 0;
        }
    }
    const char *threads=getenv("CP_GPU_BLOCK");
    if (threads && *threads) {
        const int value=cp_positive_int(threads);
        if (!has_gpu_blocks(config->ops) || value<1 || value>1024) {
            snprintf(error,capacity,"CP_GPU_BLOCK must be between 1 and 1024 and applies only to g1, g2 and g3");
            return 0;
        }
        config->options.gpu_block=value;
    }
    const char *pad=getenv("CP_GPU_PAD");
    if (pad && *pad) {
        const int value=cp_positive_int(pad);
        if (strcmp(config->ops->name,"g3") || value<1 || value>65536) {
            snprintf(error,capacity,"CP_GPU_PAD must be between 1 and 65536 and applies only to g3");
            return 0;
        }
        config->options.gpu_pad=value;
    }
    const char *init=getenv("CP_INIT");
    if (init && *init) {
        if (strcmp(init,"main") && strcmp(init,"parallel")) {
            snprintf(error,capacity,"CP_INIT must be main or parallel");
            return 0;
        }
        config->parallel_init=!strcmp(init,"parallel");
    }
    const char *reduce=getenv("CP_REDUCE");
    if (reduce && *reduce) {
        if (strcmp(reduce,"auto") && strcmp(reduce,"always")) {
            snprintf(error,capacity,"CP_REDUCE must be auto or always");
            return 0;
        }
        config->reduce_always=!strcmp(reduce,"always");
    }
    const char *k2_rows=getenv("CP_K2_ROWS");
    if (k2_rows && *k2_rows) {
        if (automatic || !is_k2(config->ops)) {
            snprintf(error,capacity,"CP_K2_ROWS applies only to k2m and k2f");
            return 0;
        }
        const int value=cp_positive_int(k2_rows);
        if (value<1 || value>6) {
            snprintf(error,capacity,"CP_K2_ROWS must be between 1 and 6");
            return 0;
        }
        config->options.k2_rows=value;
    }
    const char *block=getenv("CP_JBLOCK");
    if (!block || !*block) block=automatic ? "auto" : "off";
    if (strcmp(block,"off")) {
        if (!automatic && !has_blocks(config->ops)) {
            snprintf(error,capacity,"CP_JBLOCK applies only to k2 and k3");
            return 0;
        }
        const int value=!strcmp(block,"auto") ? cp_auto_j_block(k) : cp_positive_int(block);
        if (value<1) {
            snprintf(error,capacity,"CP_JBLOCK must be off, auto or a positive number of columns");
            return 0;
        }
        /* The automatic choice can fall back on k1, which has no cache blocks. */
        config->options.j_block=has_blocks(config->ops) ? value : 0;
    }
    /* Last, so that a rejected setting does not need a card. */
    config->gpu_units=0;
#ifdef CP_CUDA
    if (is_gpu(config->ops)) config->gpu_units=cp_gpu_units();
#endif
    if (has_gpu_blocks(config->ops) && !config->options.gpu_block)
        config->options.gpu_block=strcmp(config->ops->name,"g3") ? 256 : cp_auto_gpu_block(rows,config->gpu_units);
    return 1;
}

void cp_fill_a_for_run(double *a, int m, int n, int m0, int n0, const cp_data_config *config, int parallel) {
    if (!parallel) { cp_fill_a(a,m,n,m0,n0,config); return; }
    #pragma omp parallel for schedule(static)
    for (int i=0;i<m;++i)
        for (int j=0;j<n;++j)
            a[(size_t)i*n+j]=cp_matrix_value(config,m0+i,n0+j);
}

int cp_numa_memory_kb(long long kb[3]) {
    unsigned cpu=0, node=0;
    FILE *maps=fopen("/proc/self/numa_maps","r");
    if (!maps) return 0;
    if (syscall(SYS_getcpu,&cpu,&node,NULL)!=0) { fclose(maps); return 0; }
    long long total[3]={0,0,0};
    char line[4096];
    while (fgets(line,sizeof(line),maps)) {
        const char *size=strstr(line,"kernelpagesize_kB=");
        const long long page_kb=size ? atoll(size+18) : 4;
        for (const char *p=strstr(line," N");p;p=strstr(p+2," N")) {
            int id;
            long long pages;
            if (sscanf(p+2,"%d=%lld",&id,&pages)==2) {
                if (id==0 || id==1) total[id]+=pages*page_kb;
                if (id==(int)node) total[2]+=pages*page_kb;
            }
        }
    }
    fclose(maps);
    memcpy(kb,total,sizeof(total));
    return 1;
}
