#include "common.h"
#include "values.h"
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int cp_positive_int(const char *text) {
    if (!text || !*text) return -1;
    for (const char *p=text; *p; ++p) if (*p<'0' || *p>'9') return -1;
    char *end=NULL;
    errno=0;
    long result=strtol(text,&end,10);
    if (errno || *end || result<1 || result>INT_MAX) return -1;
    return (int)result;
}

const char *cp_dataset_name(cp_dataset dataset) {
    static const char *const names[]={"legacy","random","zero","cancellation"};
    return dataset>=CP_LEGACY && dataset<=CP_CANCELLATION ? names[dataset] : "invalid";
}

int cp_read_data_config(cp_data_config *config, char *error, size_t capacity) {
    config->dataset=CP_LEGACY;
    config->seed=0;
    const char *name=getenv("CP_DATA");
    if (name) {
        int found=0;
        for (int value=CP_LEGACY;value<=CP_CANCELLATION;++value) {
            if (!strcmp(name,cp_dataset_name((cp_dataset)value))) {
                config->dataset=(cp_dataset)value; found=1;
            }
        }
        if (!found) {
            snprintf(error,capacity,"CP_DATA must be legacy, random, zero or cancellation");
            return 0;
        }
    }
    const char *seed=getenv("CP_SEED");
    if (seed) {
        if (!*seed) {
            snprintf(error,capacity,"CP_SEED must be a decimal uint64 integer");
            return 0;
        }
        uint64_t value=0;
        for (const char *p=seed;*p;++p) {
            if (*p<'0' || *p>'9' || value>(UINT64_MAX-(uint64_t)(*p-'0'))/10) {
                snprintf(error,capacity,"CP_SEED must be a decimal uint64 integer");
                return 0;
            }
            value=value*10+(uint64_t)(*p-'0');
        }
        config->seed=value;
    }
    return 1;
}

int cp_size_product(size_t a, size_t b, size_t *result) {
    if (b && a>SIZE_MAX/b) return 0;
    *result=a*b; return 1;
}

int cp_int_count(size_t a, size_t b, int *result) {
    size_t value;
    if (!cp_size_product(a,b,&value) || value>INT_MAX) return 0;
    *result=(int)value; return 1;
}

void *cp_calloc_matrix(size_t rows, size_t columns) {
    size_t count, bytes;
    if (!cp_size_product(rows,columns,&count) ||
        !cp_size_product(count,sizeof(double),&bytes)) return NULL;
    (void)bytes;
    /* Valid buffers even for ranks with zero rows or columns. */
    return calloc(count ? count : 1,sizeof(double));
}

void *cp_alloc_matrix(size_t rows, size_t columns, cp_alloc_policy policy) {
    if (policy==CP_ALLOC_LEGACY) return cp_calloc_matrix(rows,columns);
    size_t count, bytes;
    if (!cp_size_product(rows,columns,&count) ||
        !cp_size_product(count ? count : 1,sizeof(double),&bytes)) return NULL;
    const size_t huge=(size_t)2<<20;
    const size_t alignment=(policy==CP_ALLOC_A2M && bytes>=huge) ? huge : 64;
    if (bytes>SIZE_MAX-alignment) return NULL;
    return aligned_alloc(alignment,(bytes+alignment-1)/alignment*alignment);
}

const char *cp_alloc_name(cp_alloc_policy policy) {
    static const char *const names[]={"legacy","a64","a2m"};
    return policy>=CP_ALLOC_LEGACY && policy<=CP_ALLOC_A2M ? names[policy] : "invalid";
}

void cp_partition(int global, int parts, int coord, int *start, int *count) {
    const int q=global/parts, r=global%parts;
    *count=q+(coord<r); *start=coord*q+(coord<r ? coord : r);
}

void cp_model_grid(int m, int n, int processes, int dims[2]) {
    long long least=-1;
    for (int rows=1;rows<=processes;++rows) {
        if (processes%rows) continue;
        const int columns=processes/rows;
        const long long moved=(long long)n*(rows-1)+(long long)m*(columns-1);
        if (least<0 || moved<least) { least=moved; dims[0]=rows; dims[1]=columns; }
    }
}

/* Stateless SplitMix64 finalizer; unsigned overflow is intentional.
 * Distinct domains separate A and X. Global coordinates, not ranks or
 * generation order, determine every value. This is not a cryptographic RNG.
 */
static uint64_t hash64(uint64_t value) {
    value=(value^(value>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    value=(value^(value>>27))*UINT64_C(0x94d049bb133111eb);
    return value^(value>>31);
}

static double uniform(const cp_data_config *config, int a, int b, uint64_t domain) {
    uint64_t key=((uint64_t)(uint32_t)a<<32)|(uint32_t)b;
    uint64_t bits=hash64(key+hash64(config->seed+domain));
    return (double)(bits>>11)*0x1p-53;
}

double cp_matrix_value(const cp_data_config *config, int i, int j) {
    if (config->dataset==CP_LEGACY) return matrix_value(i,j);
    if (config->dataset==CP_ZERO) return 0.0;
    double value=uniform(config,i,j,UINT64_C(0x243f6a8885a308d3));
    if (config->dataset==CP_CANCELLATION)
        return (j%2 ? -1.0 : 1.0)*(1.0+value*0x1p-12);
    return 2.0*value-1.0;
}

double cp_multivector_value(const cp_data_config *config, int j, int t) {
    if (config->dataset==CP_LEGACY) return multivector_value(j,t);
    double value=uniform(config,j,t,UINT64_C(0x13198a2e03707344));
    if (config->dataset==CP_CANCELLATION) return 1.0+value*0x1p-12;
    return 2.0*value-1.0;
}

void cp_fill_a(double *a, int m, int n, int m0, int n0, const cp_data_config *config) {
    for (int i=0;i<m;++i) for (int j=0;j<n;++j)
        a[(size_t)i*n+j]=cp_matrix_value(config,m0+i,n0+j);
}

void cp_fill_x(double *x, int n, int k, int n0, const cp_data_config *config) {
    for (int j=0;j<n;++j) for (int t=0;t<k;++t)
        x[(size_t)j*k+t]=cp_multivector_value(config,n0+j,t);
}

int cp_full_validation(int m, int n, int k) {
    return (long double)m*n*k<=20000000.0L;
}

long double cp_error_tolerance(int n, long double sum_abs) {
    long double factor=(long double)n*DBL_EPSILON;
    return 64.0L*DBL_EPSILON+8.0L*(factor/(1.0L-factor))*sum_abs;
}

void cp_check_value(double actual, long double reference, long double sum_abs,
                    int n, cp_validation *validation) {
    ++validation->checked;
    if (!isfinite(actual) || !isfinite(reference) || !isfinite(sum_abs) ||
        sum_abs<0 || n<1) {
        validation->failed=1; validation->nonfinite=1;
        validation->max_abs_error=INFINITY; validation->max_scaled_error=INFINITY;
        return;
    }
    long double difference=fabsl((long double)actual-reference);
    long double scaled=difference/cp_error_tolerance(n,sum_abs);
    if (difference>validation->max_abs_error) validation->max_abs_error=difference;
    if (scaled>validation->max_scaled_error) validation->max_scaled_error=scaled;
    if (!(scaled<=1.0L)) validation->failed=1;
}

static void reference_at(const double *y, int n, int k, int m0, int i, int t,
                         const cp_data_config *config, cp_validation *validation) {
    long double reference=0.0L, sum_abs=0.0L;
    for (int j=0;j<n;++j) {
        long double term=(long double)cp_matrix_value(config,i,j)*
                         (long double)cp_multivector_value(config,j,t);
        reference+=term; sum_abs+=fabsl(term);
    }
    cp_check_value(y[(size_t)(i-m0)*k+t],reference,sum_abs,n,validation);
}

void cp_validate_block(const double *y, int global_m, int n, int k,
                       int m0, int local_m, const cp_data_config *config,
                       cp_validation *validation) {
    size_t count=(size_t)local_m*k;
    for (size_t index=0;index<count;++index) {
        if (!isfinite(y[index])) {
            validation->failed=1; validation->nonfinite=1;
            validation->max_abs_error=INFINITY; validation->max_scaled_error=INFINITY;
        }
    }
    if (cp_full_validation(global_m,n,k)) {
        for (int i=m0;i<m0+local_m;++i) for (int t=0;t<k;++t)
            reference_at(y,n,k,m0,i,t,config,validation);
    } else {
        uint64_t total=(uint64_t)global_m*(uint64_t)k;
        unsigned int samples=total<64 ? (unsigned int)total : 64;
        for (unsigned int sample=0;sample<samples;++sample) {
            uint64_t index=0;
            if (samples>1) {
                uint64_t last=total-1, denominator=samples-1;
                index=(last/denominator)*sample+((last%denominator)*sample)/denominator;
            }
            int i=(int)(index/(uint64_t)k), t=(int)(index%(uint64_t)k);
            if (i>=m0 && i-m0<local_m) reference_at(y,n,k,m0,i,t,config,validation);
        }
    }
}
