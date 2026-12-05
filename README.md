# Y = AX: dense matrix times multivector with MPI, OpenMP and CUDA

Final project for the course *Parallel Computing Systems and Applications* (Sistemi di Calcolo Parallelo e
Applicazioni), University of Rome Tor Vergata, academic year 2025/2026. Angelo Romano, student ID 0365634.

The program computes Y ← AX in double precision, where A is a dense M×N matrix and X, Y are multivectors with k columns.
A is distributed in blocks over a two-dimensional Pr×Pc grid of MPI processes. At each product X is broadcast along
the columns of the grid, each process multiplies its own block with OpenMP, and the partial results are summed along
the rows onto column 0. A variant with CUDA kernels is studied separately. M, N, k and the grid are chosen at launch,
and the result is checked at every run.

- **Report:** [`report/report.pdf`](report/report.pdf)
- **Slides:** [`slides/slides.pdf`](slides/slides.pdf), also as [PowerPoint](slides/slides.pptx)

## Main results

Department server: 2 Xeon Silver 4210, 20 cores, 71 GB/s read bandwidth and 729 GFLOPS FP64 peak, both measured.
One process of 20 threads, matrices whose smaller side is 6000 or more:

| k | 3 | 6 | 8 | 20 | 32 |
|---|---|---|---|---|---|
| GFLOPS | 52–56 | 103–109 | 137–146 | 315–332 | 399–414 |
| % of the memory limit | 98–105 | 97–103 | 97–103 | 89–93 | 70–73 |

![GFLOPS for growing A, for three matrix shapes](report/figures/sizes.png)

For these values of k the program is 1.4 to 3.4 times faster than the OpenBLAS `dgemm` on the same CPU.

## Build

You need a C11 compiler with OpenMP, MPI and, for the GPU, CUDA. The scripts need Python 3.9 or later and no
external packages; only the plots need matplotlib.

On the department server, with the modules `gnu/14.3.0`, `openmpi/5.0.9` and `cuda/13.0`:

```bash
make -j2 all unit machine_bench          # CPU programs and unit tests
make -j2 CUDA=1 all unit gpu_bench       # GPU kernels too
make BLAS=openblas all                   # also the OpenBLAS dgemm, as a term of comparison
```

## Run

```bash
./serial M N k repetitions                         # minimal serial code
./mpi2d_omp M N k repetitions [Pr Pc]              # distributed product
./kernel_bench M N k repetitions                   # local kernel only, without MPI
./dist_vs_serial M N k repetitions Pr Pc           # direct comparison with the serial code
```

Examples on the 20-core node:

```bash
export OMP_PLACES=cores OMP_PROC_BIND=close
OMP_NUM_THREADS=20 mpirun -np 1 --bind-to none ./mpi2d_omp 8192 8192 32 100
OMP_NUM_THREADS=1 mpirun -np 20 --bind-to core ./mpi2d_omp 8192 8192 32 100        # grid chosen by the model
OMP_NUM_THREADS=1 mpirun -np 20 --bind-to core ./mpi2d_omp 8192 8192 32 100 4 5    # grid given by the user
```

Without a grid the program chooses the factorisation Pr×Pc that moves the least data, k·[N(Pr−1) + M(Pc−1)] elements
per product. Without other options it also chooses kernel and blocks by itself. Each run prints one line with the
average time, the GFLOPS (2MNk/T), the outcome of the validation and the configuration actually used.

The measured time includes the broadcast of X, the local product and the reduction of Y at every invocation.
Generating the data, preparing A and the validation are left out. For the GPU the time of the copies of X and Y is
measured and reported separately.

### Environment variables

| Variable | Values | Effect |
|---|---|---|
| `CP_DATA` | `legacy`, `random`, `zero`, `cancellation` | family of data, generated from the global indices |
| `CP_SEED` | 64-bit integer | seed of the pseudorandom data |
| `CP_KERNEL` | `auto`, `k1`, `k1f`, `k2m`, `k2f`, `k3m`, `k3f`, `g1`, `g2`, `g3`, … | local kernel; `auto` is the rule derived from the measurements |
| `CP_JBLOCK` | `off`, `auto`, number of columns | column blocks of A for the L2 cache (K2 and K3) |
| `CP_K2_ROWS` | 1–6 | rows per register block in K2 |
| `CP_ALLOC` | `legacy`, `a64`, `a2m` | alignment of the buffers |
| `CP_INIT` | `main`, `parallel` | who writes A first: this decides on which NUMA node its pages end up |
| `CP_REDUCE` | `auto`, `always` | `always` uses `MPI_Reduce` even when a row of the grid has a single process |
| `CP_PHASE_TIMING` | `off`, `phases`, `phases_sync` | separate times for Bcast, kernel and Reduce |
| `CP_GPU_BLOCK`, `CP_GPU_PAD` | integers | threads per block and empty rows of A on the card (study) |

An invalid value stops the program with a message.

## Correctness

```bash
make unit                       # unit tests of the kernels and of the core
python3 scripts/check.py        # suite: all variants, grids, k and data, against the serial code
python3 scripts/check.py --cuda # GPU kernels too (build with CUDA=1)
```

Each result is compared with a reference in `long double`. The tolerance is proportional to the sum of the absolute
values of the products (`src/common.h`). `PASS_FULL` means that all the elements were checked; `PASS_SAMPLED`, used for
large cases, checks a sample of them and verifies that the whole output is finite.

## Measurements

```bash
python3 scripts/bench.py --preset NAME            # shows the plan
python3 scripts/bench.py --preset NAME --run      # runs it
```

`bench.py` calibrates the repetitions, alternates samples from different processes, and saves logs, a manifest
(commands, environment, hashes of the sources) and a CSV summary.

## Data and figures

- `data/measurements.csv`: every sample of the final campaigns, with GFLOPS and, where measured, the times per phase.
- `data/limits.csv`: measured bandwidth and peak of CPU and GPU.
- `data/sizes_and_weak.csv`: the final table of the sizes and of the weak scaling.

```bash
python3 data/plots.py     # regenerates report/figures/*.pdf
```

## Layout

```
src/      core: data and validation (common), 2D distribution (dist2d), CPU and GPU kernels, programs
tests/    unit tests in C and comparison with the serial code
scripts/  correctness suite (check.py) and measurement tool (bench.py)
data/     final measurements and plotting script
report/   report (LaTeX sources and PDF)
slides/   presentation (PDF and PowerPoint)
```
