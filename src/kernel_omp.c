#include "common.h"

void cp_kernel_omp(const double *a, const double *x, double *y, int m, int n, int k) {
    #pragma omp parallel for schedule(static)
    for (int i=0;i<m;++i) {
        double *out=y+(size_t)i*k;
        for (int t=0;t<k;++t) out[t]=0.0;
        for (int j=0;j<n;++j) {
            const double value=a[(size_t)i*n+j];
            const double *xr=x+(size_t)j*k;
            #pragma omp simd
            for (int t=0;t<k;++t) out[t]+=value*xr[t];
        }
    }
}
