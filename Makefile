CC = gcc
MPICC = mpicc
CFLAGS = -O3 -std=c11 -Wall -Wextra -Wpedantic -march=native
OMPFLAGS = -fopenmp
LDLIBS = -lm
# Preserve finite checks and separate kernel calls even if callers set CFLAGS.
# Fast-math and link-time optimization are intentionally excluded here.
SAFEFLAGS = -fno-fast-math -fno-lto
BUILD = build

.PHONY: all clean check unit test-unit machine-smoke
all: serial mpi2d_omp kernel_bench dist_vs_serial
$(BUILD):
	mkdir -p $(BUILD)
$(BUILD)/common.o: src/common.c src/common.h src/values.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) -c $< -o $@
$(BUILD)/serial.o: src/serial.c src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) -c $< -o $@
$(BUILD)/kernel_serial.o: src/kernel_serial.c src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) -c $< -o $@
$(BUILD)/kernel_omp.o: src/kernel_omp.c src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -c $< -o $@
# The same source of K1, compiled again with FMA contraction under another name.
$(BUILD)/kernel_omp_fma.o: src/kernel_omp.c src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -ffp-contract=fast -Dcp_kernel_omp=cp_kernel_omp_fma -c $< -o $@
$(BUILD)/kernels.o: src/kernels.c src/kernels.h src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -c $< -o $@
$(BUILD)/kernel_blocked.o: src/kernel_blocked.c src/kernels.h src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -c $< -o $@
$(BUILD)/kernel_bench.o: src/kernel_bench.c src/kernels.h src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -c $< -o $@
$(BUILD)/dist2d.o: src/dist2d.c src/dist2d.h src/kernels.h src/common.h | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) -c $< -o $@
$(BUILD)/mpi2d_omp.o: src/mpi2d_omp.c src/dist2d.h src/kernels.h src/common.h | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -c $< -o $@
$(BUILD)/dist_vs_serial.o: tests/dist_vs_serial.c src/dist2d.h src/kernels.h src/common.h | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -Isrc -c $< -o $@
serial: $(BUILD)/serial.o $(BUILD)/common.o $(BUILD)/kernel_serial.o
	$(CC) $(CFLAGS) $(LDFLAGS) $(SAFEFLAGS) $^ $(LDLIBS) -o $@
KERNEL_OBJECTS = $(BUILD)/kernels.o $(BUILD)/kernel_blocked.o $(BUILD)/kernel_omp.o $(BUILD)/kernel_omp_fma.o
# GPU kernels and limits, only on request: make CUDA=1 all gpu_bench
ifeq ($(CUDA),1)
NVCC = nvcc
NVFLAGS = -O3 -arch=native -Wno-deprecated-gpu-targets
CUDA_LIB := $(shell dirname $$(dirname $$(command -v $(NVCC))))/lib64
CPPFLAGS += -DCP_CUDA
KERNEL_OBJECTS += $(BUILD)/kernel_cuda.o
LDLIBS += -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcublas -lcudart -lstdc++
$(BUILD)/kernel_cuda.o: src/kernel_cuda.cu src/kernels.h src/common.h | $(BUILD)
	$(NVCC) $(NVFLAGS) -Isrc -c $< -o $@
gpu_bench: src/gpu_bench.cu
	$(NVCC) $(NVFLAGS) $< -o $@
endif
# dgemm of a BLAS library as a reference for the measurements, only on request:
# make BLAS=openblas, or BLAS=mkl BLASLIB="-L... -lmkl_rt". Not part of the kernel.
ifneq ($(BLAS),)
BLASLIB ?= -lopenblaso
CPPFLAGS += -DCP_BLAS='"$(BLAS)"'
KERNEL_OBJECTS += $(BUILD)/kernel_blas.o
LDLIBS += $(BLASLIB)
$(BUILD)/kernel_blas.o: src/kernel_blas.c src/kernels.h src/common.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -c $< -o $@
endif
mpi2d_omp: $(BUILD)/mpi2d_omp.o $(BUILD)/dist2d.o $(BUILD)/common.o $(KERNEL_OBJECTS)
	$(MPICC) $(CFLAGS) $(LDFLAGS) $(SAFEFLAGS) $(OMPFLAGS) $^ $(LDLIBS) -o $@
# Direct functional comparison with the minimal serial kernel, required by the specification.
dist_vs_serial: $(BUILD)/dist_vs_serial.o $(BUILD)/dist2d.o $(BUILD)/common.o $(BUILD)/kernel_serial.o $(KERNEL_OBJECTS)
	$(MPICC) $(CFLAGS) $(LDFLAGS) $(SAFEFLAGS) $(OMPFLAGS) $^ $(LDLIBS) -o $@
kernel_bench: $(BUILD)/kernel_bench.o $(BUILD)/common.o $(KERNEL_OBJECTS)
	$(CC) $(CFLAGS) $(LDFLAGS) $(SAFEFLAGS) $(OMPFLAGS) $^ $(LDLIBS) -o $@
$(BUILD)/unit_core: tests/unit_core.c src/kernels.h $(BUILD)/common.o $(BUILD)/kernel_serial.o $(KERNEL_OBJECTS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) -Isrc $(filter-out %.h,$^) $(LDLIBS) -o $@
test-unit: $(BUILD)/unit_core
	OMP_NUM_THREADS=2 ./$(BUILD)/unit_core
unit: test-unit
# Machine limits for the roofline (bandwidth, FP64 peak); not part of the product.
machine_bench: src/machine_bench.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SAFEFLAGS) $(OMPFLAGS) $< $(LDLIBS) -o $@
machine-smoke: machine_bench
	OMP_NUM_THREADS=2 ./machine_bench read 16 3
	OMP_NUM_THREADS=2 ./machine_bench triad 16 3
	OMP_NUM_THREADS=2 ./machine_bench read 16 3 master
	OMP_NUM_THREADS=1 ./machine_bench peak256 1000000 3
check: all test-unit
	python3 scripts/check.py
clean:
	rm -rf $(BUILD) serial mpi2d_omp machine_bench kernel_bench dist_vs_serial
