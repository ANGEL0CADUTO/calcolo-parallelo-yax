/* The local product on the GPU (built only with make CUDA=1), behind the same table as
 * the CPU kernels. prepare copies A to the card once; run copies X to the card, computes
 * and brings Y back. The two copies of run are timed apart, because the specification
 * excludes them from the measured time, and reported through transfer_s.
 *
 *   g1  one thread per row of Y, A row-major: neighbouring threads read far apart;
 *   g2  the same loops with A column-major: neighbouring threads read neighbouring doubles;
 *   g3  A column-major, one pass per group of columns of Y: X comes from shared memory and
 *       the accumulators stay in registers. CP_GPU_PAD adds empty rows to the copy of A: it
 *       changes only the distance between columns, to measure what that distance costs;
 *   gblas, gblasn, gblasv  cuBLAS on the same copy of A, references from a library and not part
 *       of the kernel: dgemm with k rows (no reorganization), dgemm in its natural form with X
 *       and Y transposed on the card, and one dgemv for each column of X.
 */
extern "C" {
#include "kernels.h"
extern const cp_kernel_ops cp_g1_ops, cp_g2_ops, cp_g3_ops, cp_gblas_ops, cp_gblasn_ops, cp_gblasv_ops;
}
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace {

enum { G3_COLUMNS=128, G3_WIDTH=32 };

struct gpu_state {
    int m, n, k, block;
    size_t lda; /* rows from one column of the copy of A to the next: m and the empty rows */
    double *a, *x, *y;
    double moved;
    cublasHandle_t library; /* only the cuBLAS references */
    double *xt, *yt;        /* only gblasn: X and Y by columns */
};

void check(cudaError_t status, const char *what) {
    if (status==cudaSuccess) return;
    fprintf(stderr,"CP_ERROR: CUDA, %s: %s\n",what,cudaGetErrorString(status));
    exit(EXIT_FAILURE);
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__global__ void g1_kernel(const double *a, const double *x, double *y, int m, int n, int k) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=m) return;
    for (int t=0;t<k;++t) {
        double sum=0.0;
        for (int j=0;j<n;++j) sum+=a[(size_t)i*n+j]*x[(size_t)j*k+t];
        y[(size_t)i*k+t]=sum;
    }
}

__global__ void g2_kernel(const double *a, const double *x, double *y, int m, int n, int k) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=m) return;
    for (int t=0;t<k;++t) {
        double sum=0.0;
        for (int j=0;j<n;++j) sum+=a[(size_t)j*m+i]*x[(size_t)j*k+t];
        y[(size_t)i*k+t]=sum;
    }
}

/* W columns of Y starting at t0. The size is known at compile time so that the
 * accumulators can live in registers. All the threads of a block load X, also those
 * beyond the last row. */
template <int W>
__global__ void g3_kernel(const double *a, const double *x, double *y, int m, int n, int k, int t0, size_t lda) {
    __shared__ double shared_x[G3_COLUMNS*W];
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    double sum[W];
    #pragma unroll
    for (int t=0;t<W;++t) sum[t]=0.0;
    for (int j0=0;j0<n;j0+=G3_COLUMNS) {
        const int columns=n-j0<G3_COLUMNS ? n-j0 : G3_COLUMNS;
        for (int q=threadIdx.x;q<columns*W;q+=blockDim.x) shared_x[q]=x[(size_t)(j0+q/W)*k+t0+q%W];
        __syncthreads();
        if (i<m) {
            for (int j=0;j<columns;++j) {
                const double value=a[(j0+j)*lda+i];
                #pragma unroll
                for (int t=0;t<W;++t) sum[t]+=value*shared_x[j*W+t];
            }
        }
        __syncthreads();
    }
    if (i<m) {
        #pragma unroll
        for (int t=0;t<W;++t) y[(size_t)i*k+t0+t]=sum[t];
    }
}

/* Runs the instance with the largest width not above want. */
template <int W>
struct g3_launch {
    static void run(int want, int blocks, const gpu_state *s, int t0) {
        if (want==W) g3_kernel<W><<<blocks,s->block>>>(s->a,s->x,s->y,s->m,s->n,s->k,t0,s->lda);
        else g3_launch<W-1>::run(want,blocks,s,t0);
    }
};
template <>
struct g3_launch<0> {
    static void run(int, int, const gpu_state *, int) {}
};

void *prepare(const double *a, int m, int n, int k, int block, bool by_columns, int pad) {
    gpu_state *s=(gpu_state *)calloc(1,sizeof(*s));
    if (!s) return NULL;
    const size_t lda=(size_t)m+pad;
    *s=gpu_state{m,n,k,block,lda,NULL,NULL,NULL,0.0,NULL};
    if (m==0 || n==0 || k==0) return s;
    const size_t bytes_a=sizeof(double)*lda*n;
    double *copy=NULL;
    if (by_columns) {
        copy=(double *)malloc(bytes_a);
        if (!copy) { free(s); return NULL; }
        for (int i=0;i<m;++i) for (int j=0;j<n;++j) copy[(size_t)j*lda+i]=a[(size_t)i*n+j];
        /* A kernel reading an empty row would give NaN and fail the validation. */
        for (size_t i=m;i<lda;++i) for (int j=0;j<n;++j) copy[(size_t)j*lda+i]=std::nan("");
    }
    if (cudaMalloc(&s->a,bytes_a)!=cudaSuccess || cudaMalloc(&s->x,sizeof(double)*(size_t)n*k)!=cudaSuccess ||
        cudaMalloc(&s->y,sizeof(double)*(size_t)m*k)!=cudaSuccess) {
        fprintf(stderr,"CP_ERROR: not enough memory on the GPU\n");
        free(copy); free(s);
        return NULL;
    }
    check(cudaMemcpy(s->a,by_columns ? copy : a,bytes_a,cudaMemcpyHostToDevice),"copy of A");
    free(copy);
    return s;
}

void *g1_prepare(const double *a, int m, int n, int k, const cp_kernel_options *o) { return prepare(a,m,n,k,o->gpu_block,false,0); }
void *g2_prepare(const double *a, int m, int n, int k, const cp_kernel_options *o) { return prepare(a,m,n,k,o->gpu_block,true,0); }
void *g3_prepare(const double *a, int m, int n, int k, const cp_kernel_options *o) { return prepare(a,m,n,k,o->gpu_block,true,o->gpu_pad); }

void release(void *opaque) {
    gpu_state *s=(gpu_state *)opaque;
    if (!s) return;
    if (s->a) cudaFree(s->a);
    if (s->x) cudaFree(s->x);
    if (s->y) cudaFree(s->y);
    if (s->xt) cudaFree(s->xt);
    if (s->yt) cudaFree(s->yt);
    if (s->library) cublasDestroy(s->library);
    free(s);
}

double transfer(const void *opaque) { return ((const gpu_state *)opaque)->moved; }

template <typename Launch>
void product(const void *opaque, const double *x, double *y, Launch launch) {
    gpu_state *s=(gpu_state *)opaque;
    if (!s->a) { memset(y,0,sizeof(double)*(size_t)s->m*s->k); return; }
    const double start=now();
    check(cudaMemcpy(s->x,x,sizeof(double)*(size_t)s->n*s->k,cudaMemcpyHostToDevice),"copy of X");
    const double sent=now();
    launch(s,s->block ? (s->m+s->block-1)/s->block : 0);
    check(cudaGetLastError(),"launch");
    check(cudaDeviceSynchronize(),"product");
    const double computed=now();
    check(cudaMemcpy(y,s->y,sizeof(double)*(size_t)s->m*s->k,cudaMemcpyDeviceToHost),"copy of Y");
    s->moved+=(sent-start)+(now()-computed);
}

void g1_run(const void *state, const double *x, double *y) {
    product(state,x,y,[](const gpu_state *s, int blocks) { g1_kernel<<<blocks,s->block>>>(s->a,s->x,s->y,s->m,s->n,s->k); });
}

void g2_run(const void *state, const double *x, double *y) {
    product(state,x,y,[](const gpu_state *s, int blocks) { g2_kernel<<<blocks,s->block>>>(s->a,s->x,s->y,s->m,s->n,s->k); });
}

void g3_run(const void *state, const double *x, double *y) {
    product(state,x,y,[](const gpu_state *s, int blocks) {
        for (int t0=0;t0<s->k;t0+=G3_WIDTH)
            g3_launch<G3_WIDTH>::run(s->k-t0<G3_WIDTH ? s->k-t0 : G3_WIDTH,blocks,s,t0);
    });
}

/* X is n x k and Y m x k row-major, so as column-major matrices they are k x n and k x m with
 * distance k: Y^T = X^T A^T, and neither of them has to be reorganized. */
void *gblas_prepare(const double *a, int m, int n, int k, const cp_kernel_options *o) {
    gpu_state *s=(gpu_state *)prepare(a,m,n,k,o->gpu_block,true,0);
    if (s && s->a && cublasCreate(&s->library)!=CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr,"CP_ERROR: cuBLAS could not start\n");
        release(s);
        return NULL;
    }
    return s;
}

void gblas_run(const void *state, const double *x, double *y) {
    product(state,x,y,[](const gpu_state *s, int) {
        const double one=1.0, zero=0.0;
        if (cublasDgemm(s->library,CUBLAS_OP_N,CUBLAS_OP_T,s->k,s->m,s->n,&one,s->x,s->k,s->a,(int)s->lda,&zero,s->y,s->k)!=CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,"CP_ERROR: cuBLAS, dgemm failed\n");
            exit(EXIT_FAILURE);
        }
    });
}

void *gblasn_prepare(const double *a, int m, int n, int k, const cp_kernel_options *o) {
    gpu_state *s=(gpu_state *)gblas_prepare(a,m,n,k,o);
    if (!s || !s->a) return s;
    const size_t bytes_x=sizeof(double)*(size_t)n*k, bytes_y=sizeof(double)*(size_t)m*k;
    if (cudaMalloc(&s->xt,bytes_x)!=cudaSuccess || cudaMalloc(&s->yt,bytes_y)!=cudaSuccess) {
        fprintf(stderr,"CP_ERROR: not enough memory on the GPU\n");
        release(s);
        return NULL;
    }
    /* geam receives its own output as second term, multiplied by zero: it must hold numbers. */
    check(cudaMemset(s->xt,0,bytes_x),"clearing X by columns");
    check(cudaMemset(s->y,0,bytes_y),"clearing Y");
    return s;
}

/* The natural form of the library: X becomes n x k and Y is computed as m x k, both by columns. */
void gblasn_run(const void *state, const double *x, double *y) {
    product(state,x,y,[](const gpu_state *s, int) {
        const double one=1.0, zero=0.0;
        if (cublasDgeam(s->library,CUBLAS_OP_T,CUBLAS_OP_N,s->n,s->k,&one,s->x,s->k,&zero,s->xt,s->n,s->xt,s->n)!=CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(s->library,CUBLAS_OP_N,CUBLAS_OP_N,s->m,s->k,s->n,&one,s->a,(int)s->lda,s->xt,s->n,&zero,s->yt,s->m)!=CUBLAS_STATUS_SUCCESS ||
            cublasDgeam(s->library,CUBLAS_OP_T,CUBLAS_OP_N,s->k,s->m,&one,s->yt,s->m,&zero,s->y,s->k,s->y,s->k)!=CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,"CP_ERROR: cuBLAS, dgemm or dgeam failed\n");
            exit(EXIT_FAILURE);
        }
    });
}

/* Column t of the row-major X and Y is a vector with step k: one dgemv each, k passes over A. */
void gblasv_run(const void *state, const double *x, double *y) {
    product(state,x,y,[](const gpu_state *s, int) {
        const double one=1.0, zero=0.0;
        for (int t=0;t<s->k;++t) {
            if (cublasDgemv(s->library,CUBLAS_OP_N,s->m,s->n,&one,s->a,(int)s->lda,s->x+t,s->k,&zero,s->y+t,s->k)!=CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr,"CP_ERROR: cuBLAS, dgemv failed\n");
                exit(EXIT_FAILURE);
            }
        }
    });
}

}  // namespace

extern "C" {
int cp_gpu_units(void) {
    cudaDeviceProp device;
    check(cudaGetDeviceProperties(&device,0),"properties of the card");
    return device.multiProcessorCount;
}

const cp_kernel_ops cp_g1_ops={"g1",6,0,g1_prepare,g1_run,release,transfer};
const cp_kernel_ops cp_g2_ops={"g2",7,0,g2_prepare,g2_run,release,transfer};
const cp_kernel_ops cp_g3_ops={"g3",8,0,g3_prepare,g3_run,release,transfer};
const cp_kernel_ops cp_gblas_ops={"gblas",9,0,gblas_prepare,gblas_run,release,transfer};
const cp_kernel_ops cp_gblasn_ops={"gblasn",12,0,gblasn_prepare,gblasn_run,release,transfer};
const cp_kernel_ops cp_gblasv_ops={"gblasv",13,0,gblas_prepare,gblasv_run,release,transfer};
}
