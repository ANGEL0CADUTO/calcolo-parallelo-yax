/* Limits of the GPU for the roofline, like machine_bench for the CPU; not part of the product.
 *
 *   gpu_bench read SIZE_MIB REPS   reads an FP64 array with neighbouring threads on neighbouring doubles
 *   gpu_bench peak ITERATIONS REPS independent FP64 multiply-add chains in registers, without memory
 *   gpu_bench blocks ITERATIONS REPS the same work on a growing number of blocks of 256 threads
 *
 * Only the kernel is timed. Results are printed on one line, in the style of machine_bench. */
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string_view>
#include <vector>

enum { BLOCK=256, READ_BLOCKS=256, CHAINS=4, BLOCK_CHAINS=8 };

static void check(cudaError_t status, const char *what) {
    if (status==cudaSuccess) return;
    fprintf(stderr,"CP_ERROR: CUDA, %s: %s\n",what,cudaGetErrorString(status));
    exit(EXIT_FAILURE);
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__global__ void read_kernel(const double *array, double *out, long passes) {
    const long first=(long)blockIdx.x*BLOCK+threadIdx.x;
    const long step=(long)gridDim.x*BLOCK;
    double sum=0.0;
    for (long pass=0;pass<passes;++pass) sum+=array[pass*step+first];
    out[first]=sum;
}

__global__ void peak_kernel(double *out, long iterations) {
    const long id=(long)blockIdx.x*BLOCK+threadIdx.x;
    const double a=0.99999, b=1e-9*(1+threadIdx.x);
    double chain[CHAINS];
    #pragma unroll
    for (int c=0;c<CHAINS;++c) chain[c]=1.0+c*1e-3;
    for (long i=0;i<iterations;++i) {
        #pragma unroll
        for (int c=0;c<CHAINS;++c) chain[c]=chain[c]*a+b;
    }
    double sum=0.0;
    #pragma unroll
    for (int c=0;c<CHAINS;++c) sum+=chain[c];
    out[id]=sum;
}

/* int counter and more chains than peak_kernel: less loop work for each operation. */
__global__ void blocks_kernel(double *out, int iterations) {
    const int id=blockIdx.x*BLOCK+threadIdx.x;
    const double a=0.99999, b=1e-9*(1+threadIdx.x);
    double chain[BLOCK_CHAINS];
    #pragma unroll
    for (int c=0;c<BLOCK_CHAINS;++c) chain[c]=1.0+c*1e-3;
    for (int i=0;i<iterations;++i) {
        #pragma unroll
        for (int c=0;c<BLOCK_CHAINS;++c) chain[c]=chain[c]*a+b;
    }
    double sum=0.0;
    #pragma unroll
    for (int c=0;c<BLOCK_CHAINS;++c) sum+=chain[c];
    out[id]=sum;
}

static void print_times(std::vector<double> times, double *best, double *median) {
    std::sort(times.begin(),times.end());
    *best=times.front();
    *median=times[times.size()/2];
}

int main(int argc, char **argv) {
    if (argc!=4) {
        fprintf(stderr,"CP_ERROR: Usage: %s read SIZE_MIB REPS | %s peak ITERATIONS REPS | %s blocks ITERATIONS REPS\n",argv[0],argv[0],argv[0]);
        return EXIT_FAILURE;
    }
    const std::string_view test=argv[1];
    const long amount=atol(argv[2]);
    const int reps=atoi(argv[3]);
    if ((test!="read" && test!="peak" && test!="blocks") || amount<1 || reps<1) {
        fprintf(stderr,"CP_ERROR: invalid arguments\n");
        return EXIT_FAILURE;
    }
    cudaDeviceProp device;
    check(cudaGetDeviceProperties(&device,0),"device");
    std::vector<double> times;
    double best, median;
    if (test=="blocks") {
        const int counts[]={1,2,4,8,12,16,24,32,40,48,56,64,96,128,256};
        double *out;
        check(cudaMalloc(&out,sizeof(double)*256*BLOCK),"out");
        for (int blocks : counts) {
            times.clear();
            for (int rep=0;rep<reps;++rep) {
                const double start=now();
                blocks_kernel<<<blocks,BLOCK>>>(out,(int)amount);
                check(cudaGetLastError(),"launch");
                check(cudaDeviceSynchronize(),"blocks");
                times.push_back(now()-start);
            }
            print_times(times,&best,&median);
            const double flops=2.0*BLOCK_CHAINS*amount*blocks*BLOCK;
            printf("GPU_BENCH test=blocks device=\"%s\" multiprocessors=%d blocks=%d threads_per_block=%d iterations=%ld reps=%d "
                   "best_s=%.9g median_s=%.9g GFLOPS_best=%.4f GFLOPS_median=%.4f GFLOPS_per_block=%.4f\n",
                   device.name,device.multiProcessorCount,blocks,(int)BLOCK,amount,reps,best,median,flops/best/1e9,flops/median/1e9,flops/best/1e9/blocks);
        }
        return 0;
    }
    if (test=="read") {
        const long threads=(long)READ_BLOCKS*BLOCK;
        const long passes=std::max(1L,(amount<<20)/(threads*(long)sizeof(double)));
        const size_t count=(size_t)threads*passes, bytes=count*sizeof(double);
        double *array, *out;
        check(cudaMalloc(&array,bytes),"array");
        check(cudaMalloc(&out,sizeof(double)*threads),"out");
        check(cudaMemset(array,0,bytes),"first write");
        for (int rep=0;rep<reps;++rep) {
            const double start=now();
            read_kernel<<<READ_BLOCKS,BLOCK>>>(array,out,passes);
            check(cudaGetLastError(),"launch");
            check(cudaDeviceSynchronize(),"read");
            times.push_back(now()-start);
        }
        print_times(times,&best,&median);
        printf("GPU_BENCH test=read device=\"%s\" array_MiB=%.3f reps=%d bytes_per_rep=%zu best_s=%.9g median_s=%.9g "
               "GBps_best=%.4f GBps_median=%.4f\n",device.name,bytes/1048576.0,reps,bytes,best,median,bytes/best/1e9,bytes/median/1e9);
    } else {
        const int blocks=2048;
        const long threads=(long)blocks*BLOCK;
        double *out;
        check(cudaMalloc(&out,sizeof(double)*threads),"out");
        for (int rep=0;rep<reps;++rep) {
            const double start=now();
            peak_kernel<<<blocks,BLOCK>>>(out,amount);
            check(cudaGetLastError(),"launch");
            check(cudaDeviceSynchronize(),"peak");
            times.push_back(now()-start);
        }
        print_times(times,&best,&median);
        const double flops=2.0*CHAINS*amount*threads;
        printf("GPU_BENCH test=peak device=\"%s\" iterations=%ld reps=%d threads=%ld flops_per_rep=%.0f best_s=%.9g median_s=%.9g "
               "GFLOPS_best=%.4f GFLOPS_median=%.4f\n",device.name,amount,reps,threads,flops,best,median,flops/best/1e9,flops/median/1e9);
    }
    return 0;
}
