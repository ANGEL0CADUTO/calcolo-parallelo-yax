#include "common.h"

/* Deliberately minimal baseline. Separate translation unit, with LTO disabled
 * in the Makefile, preserves timed calls without volatile kernel accesses.
 */
void cp_kernel_serial(const double *a, const double *x, double *y, int m, int n, int k) {
    for (int i=0;i<m;++i) for (int t=0;t<k;++t) {
        double sum=0.0;
        for (int j=0;j<n;++j) sum+=a[(size_t)i*n+j]*x[(size_t)j*k+t];
        y[(size_t)i*k+t]=sum;
    }
}
