#ifndef VALUES_H
#define VALUES_H

/* Deterministic, exactly representable binary floating-point input values.
   Global indices are used so data are identical for every MPI partition. */
static inline double matrix_value(int i, int j) {
    return (double)(((17LL * i + 13LL * j) % 127) - 63) / 128.0;
}

static inline double multivector_value(int j, int t) {
    return (double)(((5LL * j + 11LL * t) % 29) - 10) / 16.0;
}

#endif
