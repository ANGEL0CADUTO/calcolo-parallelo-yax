#ifndef CP_COMMON_H
#define CP_COMMON_H
#include <stddef.h>
#include <stdint.h>

typedef enum { CP_LEGACY, CP_RANDOM, CP_ZERO, CP_CANCELLATION } cp_dataset;
typedef struct { cp_dataset dataset; uint64_t seed; } cp_data_config;
typedef struct {
    int failed, nonfinite;
    unsigned long long checked;
    long double max_abs_error, max_scaled_error;
} cp_validation;

int cp_positive_int(const char *text);
int cp_read_data_config(cp_data_config *config, char *error, size_t capacity);
const char *cp_dataset_name(cp_dataset dataset);
int cp_size_product(size_t a, size_t b, size_t *result);
int cp_int_count(size_t a, size_t b, int *result);
void *cp_calloc_matrix(size_t rows, size_t columns);
/* LEGACY: calloc, the historical zeroed buffers (address offset 16 when mmapped).
 * A64/A2M: aligned to 64 bytes, A2M to 2 MiB when at least 2 MiB (huge pages).
 * Aligned buffers are not zeroed: pages belong to the first thread writing them,
 * and every user writes before reading. Release with free(). */
typedef enum { CP_ALLOC_LEGACY, CP_ALLOC_A64, CP_ALLOC_A2M } cp_alloc_policy;
void *cp_alloc_matrix(size_t rows, size_t columns, cp_alloc_policy policy);
const char *cp_alloc_name(cp_alloc_policy policy);
void cp_partition(int global, int parts, int coord, int *start, int *count);
/* The Pr x Pc grid of the given processes that moves the least data at every product: X goes
 * down Pr-1 processes in each column of the grid and the parts of Y across Pc-1 in each row,
 * n(Pr-1) + m(Pc-1) elements for every column of X. With equal amounts, fewer rows. In the
 * measurements the choice is the best grid of 20 processes or within 1% of it (report,
 * section 9.4). */
void cp_model_grid(int m, int n, int processes, int dims[2]);
double cp_matrix_value(const cp_data_config *config, int i, int j);
double cp_multivector_value(const cp_data_config *config, int j, int t);
void cp_fill_a(double *a, int m, int n, int m0, int n0, const cp_data_config *config);
void cp_fill_x(double *x, int n, int k, int n0, const cp_data_config *config);
int cp_full_validation(int m, int n, int k);

/* Error bound uses the absolute sum of products, never just |reference|:
 * tolerance = 64*DBL_EPSILON + 8*gamma_N*sum_abs,
 * gamma_N = N*DBL_EPSILON/(1-N*DBL_EPSILON).
 * This conservative FP64 bound accommodates local sums and MPI reduction.
 * Reference multiplication and accumulation both use long double.
 */
long double cp_error_tolerance(int n, long double sum_abs);
void cp_check_value(double actual, long double reference, long double sum_abs,
                    int n, cp_validation *validation);
/* Always scans every local output for finiteness. Full mode checks every
 * output; sampled mode checks up to 64 evenly spaced global output indices,
 * including endpoints. Full mode is selected when M*N*k <= 20,000,000;
 * otherwise sample s uses floor(s*(M*k-1)/(min(64,M*k)-1)), with index 0
 * for a single output. Samples are identical for every process grid.
 * Initialize the accumulator to {0}; repeated calls accumulate.
 */
void cp_validate_block(const double *y, int global_m, int n, int k,
                       int m0, int local_m, const cp_data_config *config,
                       cp_validation *validation);
void cp_kernel_serial(const double *a, const double *x, double *y, int m, int n, int k);
void cp_kernel_omp(const double *a, const double *x, double *y, int m, int n, int k);
#endif
