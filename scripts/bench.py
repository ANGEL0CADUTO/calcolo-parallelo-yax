#!/usr/bin/env python3
"""Prepare a bounded benchmark plan; execute only with --run on the current host."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
import sys
import time

from harness import (PHASE_MODES, automatic_gpu_block, REQUIRED_K, command_for, common_arguments, environment, metadata,
                     new_run, positive_int, public_env, record_attempt, save_json, uint64,
                     utc_now, validate_case_metrics)


# Name, CP_KERNEL, CP_ALLOC, CP_K2_ROWS: each variant differs from another by one factor.
KERNEL_VARIANTS = (("k1-legacy", "k1", "legacy", None), ("k1-a64", "k1", "a64", None), ("k1-a2m", "k1", "a2m", None),
                   ("k1f-a64", "k1f", "a64", None), ("k2m1-a64", "k2m", "a64", "1"), ("k2m-a64", "k2m", "a64", None),
                   ("k2f-a64", "k2f", "a64", None), ("k3m-a64", "k3m", "a64", None), ("k3f-a64", "k3f", "a64", None),
                   ("k3f-a2m", "k3f", "a2m", None))
MPI_VARIANTS = (("k1-legacy", "k1", "legacy", None), ("k1-a64", "k1", "a64", None),
                ("k2f-a64", "k2f", "a64", None), ("k3f-a64", "k3f", "a64", None), ("auto-a64", "auto", "a64", None))
# Second measurement of the variants chosen earlier, with the memory on the node of the core.
RECHECK_VARIANTS = MPI_VARIANTS
# Columns of A per cache block (K4); off is K2 or K3 as they were.
K4_BLOCKS = ("off", "1024", "2048", "4096", "auto")
# Calibration of the block: the share of a 1 MiB L2 taken by one block of X and 12 rows of A,
# 8 * block * (k + 12) bytes. f75 is the first rule that was tried, f38 the one adopted.
K4_SHARES = (("f03", 1 / 32), ("f06", 1 / 16), ("f12", 1 / 8), ("f25", 1 / 4), ("f38", 3 / 8), ("f50", 1 / 2),
             ("f75", 3 / 4))
KERNEL_PRESETS = ("kernels", "kernels-ilp", "kernels-recheck", "kernels-k4", "kernels-k4-tune", "kernels-rule",
                  "gpu-variants", "gpu-scale", "gpu-blocks", "gpu-48", "gpu-auto", "gpu-pad",
                  "final-serial", "final-gpu", "final-gblas",
                  "ref-gblas", "ref-openblas-core", "ref-mkl-core")
# The parts of final-grids spoiled by another user's compilers in v16: one at a time, so that
# the machine is checked before each of them.
FINAL_GRIDS_REDO = {"final-grids-tall32": (12288, 4096, 32), "final-grids-wide3": (4096, 8192, 3),
                    "final-grids-wide8": (4096, 8192, 8), "final-grids-wide32": (4096, 8192, 32)}
# The final campaigns, from the caches to several GiB; 6000 and 12000 did not shape any choice.
FINAL_SCALES = (512, 1024, 2048, 4096, 6000, 8192, 12000, 16384)
# final-sizes one scale at a time: the machine and its free memory are checked before each.
FINAL_SIZES_PARTS = {f"final-sizes-{scale}": scale for scale in FINAL_SCALES}
# All of final-grids one part at a time, each ratio with each k: the four above and the other five.
FINAL_GRIDS_PARTS = {f"final-grids-{name}{k}": (M, N, k)
                     for name, (M, N) in (("square", (4096, 4096)), ("tall", (12288, 4096)), ("wide", (4096, 8192)))
                     for k in (3, 8, 32)}
NODE_PRESETS = ("node-numa", "node-grids", "node-k4", "gpu-vs-cpu", "gpu-ranks", "gpu-vs-cpu-48", "gpu-vs-cpu-auto",
                "final-sizes", "final-strong", "final-weak", "final-grids", "final-vs", *FINAL_GRIDS_PARTS, *FINAL_SIZES_PARTS,
                "ref-reduce", "ref-reduce-tall", "ref-openblas", "ref-mkl", "ref-openblas-largek")
SOCKET_CORES = 10
PRESETS = ("pilot", "full", "diagnostic", *KERNEL_PRESETS, "kernels-mpi", "kernels-k4-mpi", *NODE_PRESETS)
# Sizes around the threshold of the automatic rule. 4096/4104 and 8192/8200 differ only in the
# distance between the rows of A; every row still starts on a cache line.
RULE_SIZES = (1504, 3000, 4096, 4104, 6000, 8192, 8200)
# The whole node, Pr x Pc with threads per rank: every factorization of each number of ranks.
# Five ranks of four threads are missing: one would sit on both sockets and Open MPI refuses it.
NODE_GRIDS = ((1, 20, 1), (2, 10, 1), (4, 5, 1), (5, 4, 1), (10, 2, 1), (20, 1, 1),
              (1, 10, 2), (2, 5, 2), (5, 2, 2), (10, 1, 2),
              (1, 4, 5), (2, 2, 5), (4, 1, 5),
              (1, 2, 10), (2, 1, 10),
              (1, 1, 20))
FINAL_CORES = (1, 2, 4, 8, 10, 16, 20)
# Campaigns made before the automatic choice measure the original kernel: they stay as they were.
ORIGINAL_KERNEL = {"CP_KERNEL": "k1", "CP_ALLOC": "legacy"}


def variant_env(kernel: str, alloc: str, rows: str | None, block: str | None = None) -> dict:
    env = {"CP_KERNEL": kernel, "CP_ALLOC": alloc}
    if rows:
        env["CP_K2_ROWS"] = rows
    if block:
        env["CP_JBLOCK"] = block
    return env


def final_shapes(scale: int) -> tuple:
    """The three ratios of the specification: M=N, M=3N and N=2M."""
    return ((scale, scale), (3 * scale, scale), (scale, 2 * scale))


def model_grid(M: int, N: int, ranks: int) -> tuple[int, int]:
    """Pr x Pc moving the least data in Bcast and Reduce, N(Pr-1) + M(Pc-1); fewer rows on a tie."""
    grids = [(Pr, ranks // Pr) for Pr in range(1, ranks + 1) if ranks % Pr == 0]
    return min(grids, key=lambda grid: (N * (grid[0] - 1) + M * (grid[1] - 1), grid[0]))


def gpu_env_256(kernel: str) -> dict:
    """The fixed blocks of the first GPU campaigns: these presets keep measuring the same thing."""
    return {**variant_env(kernel, "a64", None), "CP_GPU_BLOCK": "256"}


def share_levels(k: int, columns: int, labels: tuple[str, ...] | None = None) -> list[tuple[str, str]]:
    """off, then each share whose block is below the local columns: a larger block is off again."""
    levels = [("off", "off")]
    for label, share in K4_SHARES:
        block = int(share * 1024**2 / (8 * (k + 12)))
        if block < columns and (labels is None or label in labels):
            levels.append((label, str(block)))
    return levels


def kernel_case(cases: list, kind: str, M: int, N: int, k: int, variant: str, env: dict, seed: int,
                dataset: str, Pr: int = 1, Pc: int = 1, threads: int = 1) -> None:
    cases.append({"id": f"b{len(cases):03d}-{M}x{N}-k{k}-{Pr}x{Pc}-t{threads}-{variant}", "kind": kind, "M": M, "N": N,
                  "k": k, "shape": "square" if M == N else ("tall" if M > N else "wide"), "scale": min(M, N), "Pr": Pr, "Pc": Pc, "ranks": Pr * Pc, "threads": threads,
                  "dataset": dataset, "seed": seed, "variant": variant, "env": env,
                  "memory_estimate_bytes": memory_estimate(M, N, k, Pr, Pc)})


def memory_estimate(M: int, N: int, k: int, Pr: int, Pc: int) -> int:
    """Conservative application buffers + 16 MiB/rank reserve, not an RSS guarantee."""
    return 8 * (2 * M * N + (Pr + 2) * N * k + (2 * Pc + 2) * M * k) + Pr * Pc * 16 * 1024**2


def build_plan(preset: str, seed: int = 20261022, dataset: str = "random") -> list[dict]:
    if preset not in PRESETS:
        raise ValueError("unknown benchmark preset")
    cases = []
    if preset == "kernels":
        # One core, kernel only: every variant, every required k, memory levels from L2 to DRAM.
        for size in (256, 1024, 4096):
            for k in REQUIRED_K:
                for variant, kernel, alloc, rows in KERNEL_VARIANTS:
                    kernel_case(cases, "kernel", size, size, k, variant, variant_env(kernel, alloc, rows), seed, dataset)
        return cases
    if preset == "kernels-recheck":
        # After the changes of K4 and of the distributed module: the same kernels, the same sizes.
        for size in (256, 1024, 4096):
            for k in REQUIRED_K:
                for variant, kernel, alloc, rows in RECHECK_VARIANTS:
                    kernel_case(cases, "kernel", size, size, k, variant, variant_env(kernel, alloc, rows), seed, dataset)
        return cases
    if preset == "kernels-k4":
        # One factor: the columns of A per cache block, where X no longer fits in L2.
        for size in (4096, 8192):
            for k in (8, 20, 32):
                for kernel in ("k2f", "k3f"):
                    for block in K4_BLOCKS:
                        kernel_case(cases, "kernel", size, size, k, f"{kernel}-{block}",
                                    variant_env(kernel, "a64", None, block), seed, dataset)
        return cases
    if preset == "kernels-k4-tune":
        # One core: only the block changes, from far below the best block found earlier up to the first rule.
        for size in (1024, 2048, 4096, 8192):
            for k in REQUIRED_K:
                for kernel in (("k2f", "k3f") if k % 4 == 0 else ("k3f",)):
                    for level, block in share_levels(k, size):
                        kernel_case(cases, "kernel", size, size, k, f"{kernel}-{level}",
                                    variant_env(kernel, "a64", None, block), seed, dataset)
        return cases
    if preset == "kernels-k4-mpi":
        # The same blocks in the whole product: on the local columns of each rank, and with threads.
        for size, k, grids in ((4096, 8, ((2, 2, 1), (1, 1, 4))), (4096, 32, ((2, 2, 1), (1, 1, 4))),
                               (8192, 32, ((1, 1, 4),))):
            for Pr, Pc, threads in grids:
                for kernel in ("k2f", "k3f"):
                    for level, block in share_levels(k, size // Pc, ("f12", "f25", "f50")):
                        kernel_case(cases, "mpi", size, size, k, f"{kernel}-{level}",
                                    variant_env(kernel, "a64", None, block), seed, dataset, Pr, Pc, threads)
        return cases
    if preset == "kernels-rule":
        # One core, the automatic rule on other sizes: the program left to itself against
        # each kernel with and without the block that the rule would choose.
        for size in RULE_SIZES:
            for k in REQUIRED_K:
                kernel_case(cases, "kernel", size, size, k, "auto-a64", variant_env("auto", "a64", None), seed, dataset)
                for kernel in (("k2f", "k3f") if k % 4 == 0 else ("k3f",)):
                    for level, block in share_levels(k, size, ("f38",)):
                        kernel_case(cases, "kernel", size, size, k, f"{kernel}-{level}",
                                    variant_env(kernel, "a64", None, block), seed, dataset)
        return cases
    if preset == "gpu-variants":
        # One card, kernel only: only the access pattern changes from g1 to g2 and from g2 to g3.
        for size in (1024, 4096, 8192):
            for k in (3, 8, 32):
                for kernel in ("g1", "g2", "g3"):
                    kernel_case(cases, "kernel", size, size, k, kernel, gpu_env_256(kernel), seed, dataset)
        return cases
    if preset == "gpu-blocks":
        # One factor: the threads per block of g3, around the size that fills the card's units.
        for size, blocks in ((1024, (16, 32, 64, 128, 256)), (2048, (16, 32, 64, 128, 256)), (4096, (32, 64, 128, 256, 512)),
                             (8192, (32, 64, 128, 256, 512)), (16384, (128, 256, 512))):
            for k in (3, 8, 32):
                for block in blocks:
                    kernel_case(cases, "kernel", size, size, k, f"g3-b{block}",
                                {**variant_env("g3", "a64", None), "CP_GPU_BLOCK": str(block)}, seed, dataset)
        return cases
    if preset == "gpu-48":
        # Blocks as many as the 48 units of the card, or twice as many, against fixed sizes; sizes
        # that are not powers of two included. The largest matrices keep only the best fixed size.
        for size, fixed in ((1024, (64, 128, 256)), (2048, (64, 128, 256)), (3000, (64, 128, 256)), (4096, (64, 128, 256)),
                            (6000, (64, 128, 256)), (8192, (64, 128, 256)), (12000, (128,)), (16384, (128,))):
            levels = {}
            for label, threads in (("n48", math.ceil(size / 48)), ("n96", math.ceil(size / 96)), *((f"b{t}", t) for t in fixed)):
                levels.setdefault(threads, label)
            for k in (3, 8, 32):
                for threads, label in levels.items():
                    kernel_case(cases, "kernel", size, size, k, f"g3-{label}",
                                {**variant_env("g3", "a64", None), "CP_GPU_BLOCK": str(threads)}, seed, dataset)
        return cases
    if preset == "gpu-auto":
        # The program's own threads per block against fixed sizes, on sizes and shapes that did
        # not contribute to the rule: M=N, M=3N and N=2M.
        for M, N in ((1500, 1500), (2500, 2500), (3500, 3500), (5000, 5000), (7000, 7000), (10000, 10000),
                     (3072, 1024), (12288, 4096), (2048, 4096), (4096, 8192)):
            for k in (3, 8, 32):
                kernel_case(cases, "kernel", M, N, k, "g3-auto", variant_env("g3", "a64", None), seed, dataset)
                for threads in (64, 128, 256):
                    if threads != automatic_gpu_block(M, 48):
                        kernel_case(cases, "kernel", M, N, k, f"g3-b{threads}",
                                    {**variant_env("g3", "a64", None), "CP_GPU_BLOCK": str(threads)}, seed, dataset)
        # 8192 fell below the sizes around it: the same choice just below and just above.
        for size in (8000, 8192, 8200):
            for k in (3, 8, 32):
                kernel_case(cases, "kernel", size, size, k, "g3-auto", variant_env("g3", "a64", None), seed, dataset)
        return cases
    if preset == "final-serial":
        # One core: the minimal serial program, the starter's kernel and the program left to itself.
        for size in (512, 1024, 2048, 4096, 8192):
            for k in REQUIRED_K:
                kernel_case(cases, "serial", size, size, k, "serial", {}, seed, dataset)
                kernel_case(cases, "kernel", size, size, k, "k1-legacy", dict(ORIGINAL_KERNEL), seed, dataset)
                kernel_case(cases, "kernel", size, size, k, "auto", variant_env("auto", "a64", None), seed, dataset)
        return cases
    if preset == "final-sizes" or preset in FINAL_SIZES_PARTS:
        # The whole node, every ratio and k, growing: one rank of 20 threads and, on fewer sizes,
        # 20 ranks on the grid that moves the least data.
        automatic = variant_env("auto", "a64", None)
        for scale in (FINAL_SCALES if preset == "final-sizes" else (FINAL_SIZES_PARTS[preset],)):
            for M, N in final_shapes(scale):
                for k in REQUIRED_K:
                    kernel_case(cases, "mpi", M, N, k, "omp", automatic, seed, dataset, 1, 1, 20)
                    if scale in (2048, 4096, 8192, 16384) and k in (3, 8, 32):
                        kernel_case(cases, "mpi", M, N, k, "mpi", automatic, seed, dataset, *model_grid(M, N, 20), 1)
        return cases
    if preset == "final-strong":
        # A fixed matrix on more and more cores, with threads and with ranks.
        automatic = variant_env("auto", "a64", None)
        for size in (4096, 8192):
            for k in (3, 8, 32):
                for cores in FINAL_CORES:
                    kernel_case(cases, "mpi", size, size, k, "omp", automatic, seed, dataset, 1, 1, cores)
                    if cores > 1:
                        kernel_case(cases, "mpi", size, size, k, "mpi", automatic, seed, dataset, *model_grid(size, size, cores), 1)
        return cases
    if preset == "final-weak":
        # The same work per core: threads on a matrix growing with the cores, and ranks each
        # keeping a local block of 4096 x 4096.
        automatic = variant_env("auto", "a64", None)
        for k in (3, 8, 32):
            for cores in FINAL_CORES:
                side = round(4096 * math.sqrt(cores))
                kernel_case(cases, "mpi", side, side, k, "omp", automatic, seed, dataset, 1, 1, cores)
                if cores > 1:
                    Pr, Pc = model_grid(1, 1, cores)
                    kernel_case(cases, "mpi", Pr * 4096, Pc * 4096, k, "mpi", automatic, seed, dataset, Pr, Pc, 1)
        return cases
    if preset == "final-grids":
        # Every way of using 20 cores on the three ratios: earlier campaigns covered only M=N.
        for M, N in final_shapes(4096):
            for k in (3, 8, 32):
                for Pr, Pc, threads in NODE_GRIDS:
                    kernel_case(cases, "mpi", M, N, k, "auto-a64", variant_env("auto", "a64", None), seed, dataset, Pr, Pc, threads)
        return cases
    if preset == "ref-reduce":
        # One factor: Y summed with MPI_Reduce along a row of one process, as before, or written
        # by the kernel itself. One rank of 20 threads and one rank per socket.
        automatic = variant_env("auto", "a64", None)
        for M, N in ((4096, 4096), (8192, 8192), (16384, 16384), (12288, 4096), (4096, 8192)):
            for k in (3, 8, 32):
                for Pr, threads in ((1, 20), (2, 10)):
                    kernel_case(cases, "mpi", M, N, k, "direct", automatic, seed, dataset, Pr, 1, threads)
                    kernel_case(cases, "mpi", M, N, k, "reduce", {**automatic, "CP_REDUCE": "always"}, seed, dataset, Pr, 1, threads)
        return cases
    if preset == "ref-reduce-tall":
        # The same single factor on the two largest tall matrices, where the comparison of v18
        # did not reach and the measurements came out slow at random: if Y written by the
        # kernel had a cost there, only this would show it.
        automatic = variant_env("auto", "a64", None)
        for M, N in ((36000, 12000), (49152, 16384)):
            for k in (3, 8, 32):
                kernel_case(cases, "mpi", M, N, k, "direct", automatic, seed, dataset, 1, 1, 20)
                kernel_case(cases, "mpi", M, N, k, "reduce", {**automatic, "CP_REDUCE": "always"}, seed, dataset, 1, 1, 20)
        return cases
    if preset in ("ref-openblas", "ref-mkl"):
        # The whole node: the program left to itself against dgemm of a library, in its two
        # forms. A written by the threads for everybody, as the automatic kernel does.
        library = preset[4:]
        shapes = [(size, size, REQUIRED_K) for size in (2048, 4096, 8192)] + [(12288, 4096, (3, 8, 32)), (4096, 8192, (3, 8, 32))]
        for M, N, ks in shapes:
            for k in ks:
                kernel_case(cases, "mpi", M, N, k, "auto", variant_env("auto", "a64", None), seed, dataset, 1, 1, 20)
                for form in ("n", "t"):
                    kernel_case(cases, "mpi", M, N, k, library + form,
                                {**variant_env(library + form, "a64", None), "CP_INIT": "parallel"}, seed, dataset, 1, 1, 20)
        return cases
    if preset in ("ref-openblas-core", "ref-mkl-core"):
        # One core, kernel only: how far the micro-kernels are from those of a library.
        library = preset[4:-5]
        for size in (1024, 4096):
            for k in REQUIRED_K:
                kernel_case(cases, "kernel", size, size, k, "auto", variant_env("auto", "a64", None), seed, dataset)
                for form in ("n", "t"):
                    kernel_case(cases, "kernel", size, size, k, library + form, variant_env(library + form, "a64", None), seed, dataset)
        return cases
    if preset == "ref-gblas":
        # G3 against cuBLAS in three forms: the library must be given its best chance.
        for size in (2048, 4096, 6000, 8192):
            for k in (3, 8, 32):
                for kernel in ("g3", "gblas", "gblasn", "gblasv"):
                    kernel_case(cases, "kernel", size, size, k, kernel, variant_env(kernel, "a64", None), seed, dataset)
        return cases
    if preset == "ref-openblas-largek":
        # Far above the k of the specification, up to a square product, where dgemm is at home:
        # it says whether the library works as it should on this machine, and from which k a
        # kernel made for few columns of X falls behind it.
        for k in (64, 256, 1024, 4096):
            kernel_case(cases, "mpi", 4096, 4096, k, "auto", variant_env("auto", "a64", None), seed, dataset, 1, 1, 20)
            for form in ("n", "t"):
                kernel_case(cases, "mpi", 4096, 4096, k, "openblas" + form,
                            {**variant_env("openblas" + form, "a64", None), "CP_INIT": "parallel"}, seed, dataset, 1, 1, 20)
        return cases
    if preset in FINAL_GRIDS_PARTS:
        M, N, k = FINAL_GRIDS_PARTS[preset]
        for Pr, Pc, threads in NODE_GRIDS:
            kernel_case(cases, "mpi", M, N, k, "auto-a64", variant_env("auto", "a64", None), seed, dataset, Pr, Pc, threads)
        return cases
    if preset == "final-gpu":
        # G3 left to its rule, every k and ratio, growing. Rectangles stop earlier: the cases are slow.
        for scale in (1024, 2048, 4096, 6000, 8192, 12000, 16384):
            for M, N in final_shapes(scale) if scale in (1024, 2048, 4096, 8192) else ((scale, scale),):
                for k in REQUIRED_K:
                    kernel_case(cases, "kernel", M, N, k, "g3-auto", variant_env("g3", "a64", None), seed, dataset)
        return cases
    if preset == "final-gblas":
        # How far from a library: G3 and dgemm of cuBLAS in the same campaign.
        for size in (2048, 4096, 6000, 8192):
            for k in (3, 8, 32):
                for kernel in ("g3", "gblas"):
                    kernel_case(cases, "kernel", size, size, k, kernel, variant_env(kernel, "a64", None), seed, dataset)
        return cases
    if preset == "final-vs":
        # GPU and CPU in one campaign, each with its own choices, and G3 at 8192 with the empty
        # rows that avoid its slow state, so that the report can show both values.
        for size in (4096, 6000, 8192):
            for k in REQUIRED_K:
                kernel_case(cases, "mpi", size, size, k, "cpu-auto", variant_env("auto", "a64", None), seed, dataset, 1, 1, 20)
                kernel_case(cases, "mpi", size, size, k, "gpu-auto", variant_env("g3", "a64", None), seed, dataset, 1, 1, 1)
                if size == 8192:
                    kernel_case(cases, "mpi", size, size, k, "gpu-pad8", {**variant_env("g3", "a64", None), "CP_GPU_PAD": "8"}, seed, dataset, 1, 1, 1)
        return cases
    if preset == "gpu-pad":
        # Is the fall of g3 at exactly 8192 rows due to the 64 KiB between the columns of A?
        # Empty rows in the copy of A change only that distance: away from 64 KiB at 8192, onto it
        # at 8000. 8192x8000 and 8000x8192 tell rows from columns without any empty row, and 4096
        # and 16384 say whether other powers of two behave the same.
        for M, N, pads in ((8192, 8192, (0, 1, 8, 64, 8192)), (8000, 8000, (0, 192)), (8200, 8200, (0,)),
                           (8192, 8000, (0, 8)), (8000, 8192, (0,)), (4096, 4096, (0, 8)), (16384, 16384, (0, 8))):
            for k in (3, 8, 32):
                for pad in pads:
                    env = variant_env("g3", "a64", None)
                    kernel_case(cases, "kernel", M, N, k, f"g3-pad{pad}", {**env, "CP_GPU_PAD": str(pad)} if pad else env, seed, dataset)
        return cases
    if preset == "gpu-vs-cpu-auto":
        # GPU and CPU in one campaign, each with the choices it makes by itself.
        for size in (4096, 8192):
            for k in REQUIRED_K:
                kernel_case(cases, "mpi", size, size, k, "cpu-auto", variant_env("auto", "a64", None), seed, dataset, 1, 1, 20)
                kernel_case(cases, "mpi", size, size, k, "gpu-auto", variant_env("g3", "a64", None), seed, dataset, 1, 1, 1)
        return cases
    if preset == "gpu-vs-cpu-48":
        # GPU and CPU in one campaign, the card with 48 blocks and with the old default.
        for size in (4096, 8192):
            for k in REQUIRED_K:
                kernel_case(cases, "mpi", size, size, k, "cpu-auto", variant_env("auto", "a64", None), seed, dataset, 1, 1, 20)
                kernel_case(cases, "mpi", size, size, k, "gpu-b256", {**variant_env("g3", "a64", None), "CP_GPU_BLOCK": "256"}, seed, dataset, 1, 1, 1)
                kernel_case(cases, "mpi", size, size, k, "gpu-n48", {**variant_env("g3", "a64", None), "CP_GPU_BLOCK": str(math.ceil(size / 48))}, seed, dataset, 1, 1, 1)
        return cases
    if preset == "gpu-scale":
        # Where the card ends up as A grows, for the required k.
        for kernel, sizes in (("g2", (1024, 4096, 8192)), ("g3", (1024, 4096, 8192, 16384))):
            for size in sizes:
                for k in REQUIRED_K:
                    kernel_case(cases, "kernel", size, size, k, kernel, gpu_env_256(kernel), seed, dataset)
        return cases
    if preset == "gpu-vs-cpu":
        # The whole product in the same campaign: the card and the best CPU layout at 20 threads.
        for size in (4096, 8192):
            for k in REQUIRED_K:
                kernel_case(cases, "mpi", size, size, k, "cpu-auto", variant_env("auto", "a64", None), seed, dataset, 1, 1, 20)
                kernel_case(cases, "mpi", size, size, k, "gpu-g3", gpu_env_256("g3"), seed, dataset, 1, 1, 1)
        return cases
    if preset == "gpu-ranks":
        # Several ranks share the only card: contention, not scalability.
        for k in (8, 32):
            for Pr, Pc in ((1, 1), (2, 1), (1, 2), (2, 2), (4, 1)):
                kernel_case(cases, "mpi", 4096, 4096, k, "g3", gpu_env_256("g3"), seed, dataset, Pr, Pc, 1)
        return cases
    if preset == "node-numa":
        # Who writes A first: the main thread or each thread on its own rows. k3f copies A in
        # parallel anyway and 2x1 has one rank per socket: both are controls.
        for size, ks in ((2048, (32,)), (8192, (3, 32))):
            for k in ks:
                for kernel in (("k2f", "k3f") if k % 4 == 0 else ("k3f",)):
                    for Pr, Pc, threads in ((1, 1, 20), (2, 1, 10)):
                        for init in ("main", "parallel"):
                            kernel_case(cases, "mpi", size, size, k, f"{kernel}-{init}",
                                        {**variant_env(kernel, "a64", None, "auto"), "CP_INIT": init}, seed, dataset,
                                        Pr, Pc, threads)
        for init in ("main", "parallel"):
            kernel_case(cases, "mpi", 8192, 8192, 32, f"k1-{init}", {**variant_env("k1", "a64", None), "CP_INIT": init},
                        seed, dataset, 1, 1, 20)
        return cases
    if preset == "node-grids":
        # The program left to itself on all 20 cores: every number of ranks and every grid.
        for size in (4096, 8192):
            for k in (3, 8, 32):
                for Pr, Pc, threads in NODE_GRIDS:
                    kernel_case(cases, "mpi", size, size, k, "auto-a64", variant_env("auto", "a64", None), seed, dataset,
                                Pr, Pc, threads)
        return cases
    if preset == "node-k4":
        # The choices of the rule on the whole node: kernel and blocks, one factor at a time.
        for k in (8, 32):
            for Pr, Pc, threads in ((1, 1, 20), (2, 1, 10), (1, 2, 10), (4, 5, 1)):
                for kernel in ("k2f", "k3f"):
                    for block in ("off", "auto"):
                        kernel_case(cases, "mpi", 8192, 8192, k, f"{kernel}-{block}",
                                    variant_env(kernel, "a64", None, block), seed, dataset, Pr, Pc, threads)
        return cases
    if preset == "kernels-ilp":
        # All data in L1: only the number of independent accumulators changes.
        for rows in ("1", "2", "3", "4", "5", "6"):
            for kernel in ("k2m", "k2f"):
                kernel_case(cases, "kernel", 30, 64, 8, f"{kernel}{rows}", variant_env(kernel, "a64", rows), seed, dataset)
        return cases
    if preset == "kernels-mpi":
        # The whole product on four cores: grids and processes/threads, old and new kernels.
        for k in (3, 32):
            for Pr, Pc, threads in ((1, 4, 1), (2, 2, 1), (4, 1, 1), (1, 1, 4), (2, 1, 2)):
                for variant, kernel, alloc, rows in MPI_VARIANTS:
                    kernel_case(cases, "mpi", 1024, 1024, k, variant, variant_env(kernel, alloc, rows), seed, dataset,
                                Pr, Pc, threads)
        return cases
    configs = [("serial", 1, 1, 1), ("mpi", 1, 1, 1), ("mpi", 2, 2, 1), ("mpi", 2, 1, 2)]
    if preset == "full":
        configs += [("mpi", 1, 1, 2), ("mpi", 2, 1, 1), ("mpi", 1, 2, 2),
                    ("mpi", 1, 4, 1), ("mpi", 4, 1, 1)]
    if preset == "diagnostic":
        configs = [("serial", 1, 1, 1), ("mpi", 1, 1, 1),
                   ("mpi", 1, 1, 2), ("mpi", 1, 1, 4),
                   ("mpi", 1, 4, 1), ("mpi", 2, 2, 1), ("mpi", 4, 1, 1),
                   ("mpi", 1, 2, 2), ("mpi", 2, 1, 2)]
    for size in ((1024,) if preset == "diagnostic" else (512, 1024)):
        shapes = [("square", size, size)]
        if preset == "full":
            shapes += [("tall", 3 * size, size), ("wide", size, 2 * size)]
        for shape, M, N in shapes:
            for k in (REQUIRED_K if preset == "full" else (3, 32)):
                for kind, Pr, Pc, threads in configs:
                    cases.append({"id": f"b{len(cases):03d}-{shape}-n{size}-k{k}-{kind}-{Pr}x{Pc}-t{threads}",
                                  "kind": kind, "M": M, "N": N, "k": k, "shape": shape,
                                  "scale": size, "Pr": Pr, "Pc": Pc, "ranks": Pr * Pc,
                                  "threads": threads, "dataset": dataset, "seed": seed,
                                  "memory_estimate_bytes": memory_estimate(M, N, k, Pr, Pc)})
                    if kind == "mpi":
                        cases[-1]["env"] = dict(ORIGINAL_KERNEL)
    return cases


def summarize(attempts: list[dict]) -> dict:
    times = [attempt["metrics"]["avg_s"] for attempt in attempts]
    q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
    return {"samples": len(times), "mean_avg_s": statistics.fmean(times),
            "median_avg_s": statistics.median(times), "q1_avg_s": q1, "q3_avg_s": q3,
            "iqr_avg_s": q3 - q1, "min_avg_s": min(times), "max_avg_s": max(times),
            "validation_statuses": [attempt["metrics"]["validation"] for attempt in attempts]}


def comparison_key(case: dict) -> tuple:
    return tuple(case[key] for key in ("M", "N", "k", "dataset", "seed"))


def attach_speedups(rows: list[dict]) -> None:
    serial, same_kernel = {}, {}
    for row in rows:
        if row["status"] != "PASS":
            continue
        key = comparison_key(row["case"])
        if row["case"]["kind"] == "serial":
            serial[key] = row["summary"]["median_avg_s"]
        elif row["case"]["kind"] == "mpi" and row["case"]["ranks"] == 1 and row["case"]["threads"] == 1 \
                and "variant" not in row["case"]:
            same_kernel[key] = row["summary"]["median_avg_s"]
    for row in rows:
        if row["status"] != "PASS":
            continue
        key, summary = comparison_key(row["case"]), row["summary"]
        duration = summary["median_avg_s"]
        summary["speedup_vs_serial_minimal"] = serial[key] / duration if key in serial else None
        summary["speedup_vs_mpi_p1t1"] = same_kernel[key] / duration if key in same_kernel else None
        cores = row["case"]["ranks"] * row["case"]["threads"]
        summary["efficiency_vs_mpi_p1t1_per_requested_thread"] = (
            summary["speedup_vs_mpi_p1t1"] / cores
            if row["case"]["kind"] == "mpi" and key in same_kernel else None)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["case_id", "status", "variant", "M", "N", "k", "kind", "ranks", "Pr", "Pc", "threads",
              "dataset", "seed", "reps", "samples", "mean_avg_s", "median_avg_s", "iqr_avg_s",
              "median_GFLOPS", "speedup_vs_serial_minimal", "speedup_vs_mpi_p1t1",
              "efficiency_vs_mpi_p1t1_per_requested_thread", "validation_statuses", "target_reached"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            values = {**row["case"], **row.get("summary", {}), "case_id": row["case"]["id"],
                      "status": row["status"], "reps": row.get("reps"),
                      "target_reached": row.get("target_reached")}
            values["validation_statuses"] = ",".join(values.get("validation_statuses", []))
            writer.writerow(values)


def check_attempt(case: dict, attempt: dict) -> None:
    if attempt["error"]:
        raise ValueError(attempt["error"])
    values = attempt["metrics"]
    validate_case_metrics(case, values, attempt.get("reps"))
    mode = case.get("env", {}).get("CP_PHASE_TIMING", "off")
    if case["kind"] == "mpi" and values.get("phase_timing", "off") != mode:
        raise ValueError(f"reported phase_timing differs from requested {mode}")
    phases = attempt.get("phases")
    if mode == "off" and phases is not None:
        raise ValueError("phase lines present although phase timing is off")
    if case["kind"] == "mpi" and mode != "off":
        if phases is None or phases["mode"] != mode:
            raise ValueError("requested phase timing missing from output")
        if phases["summary"]["ph_ranks"] != case["ranks"] or phases["summary"]["ph_reps"] != attempt.get("reps"):
            raise ValueError("phase timing ranks or repetitions differ from the case")
    expected_gflops = 2 * case["M"] * case["N"] * case["k"] / values["avg_s"] / 1e9
    if not math.isclose(values["GFLOPS"], expected_gflops, rel_tol=0.02, abs_tol=0.001):
        raise ValueError("reported GFLOPS inconsistent with timed dimensions")


PHASE_FIELDS = ("bcast", "kernel", "reduce", "wait", "iter")


def summarize_phases(attempts: list[dict]) -> dict | None:
    """Median over fresh-process samples of per-rank mean phase times; never pooled reps."""
    runs = [a["phases"] for a in attempts if a.get("phases")]
    if not runs:
        return None
    ranks = []
    for index, first in enumerate(runs[0]["ranks"]):
        entry = {key: first[key] for key in ("ph_rank", "ph_row", "ph_col", "ph_mloc", "ph_nloc")}
        for field in PHASE_FIELDS:
            entry[f"{field}_mean_s_median"] = statistics.median(
                run["ranks"][index][f"ph_{field}_mean_s"] for run in runs)
        ranks.append(entry)
    slowest = {f"slowest_{field}_mean_s_median": statistics.median(
        run["summary"][f"ph_slowest_{field}_mean_s"] for run in runs) for field in PHASE_FIELDS}
    ratios = [run["summary"]["ph_batch_over_ordinary"] for run in runs]
    return {"mode": runs[0]["mode"], "samples": len(runs), "ranks": ranks, **slowest,
            "batch_over_ordinary_median": statistics.median(ratios),
            "batch_over_ordinary_min": min(ratios), "batch_over_ordinary_max": max(ratios)}


def write_phase_csv(path: Path, rows: list[dict]) -> None:
    fields = ["case_id", "k", "Pr", "Pc", "threads", "mode", "samples", "ph_rank", "ph_row",
              "ph_col", "ph_mloc", "ph_nloc", *[f"{f}_mean_s_median" for f in PHASE_FIELDS],
              "batch_over_ordinary_median"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            phases = row.get("phase_summary")
            if not phases:
                continue
            for rank in phases["ranks"]:
                writer.writerow({**row["case"], **phases, **rank, "case_id": row["case"]["id"]})


def workload_groups(cases: list[dict]) -> list[list[dict]]:
    """Keep paired configurations together; never pool different mathematical inputs."""
    groups = {}
    for case in cases:
        groups.setdefault(comparison_key(case), []).append(case)
    return list(groups.values())


def sample_schedule(cases: list[dict], samples: int, order: str) -> list[dict]:
    """An explicit deterministic order; forward/reverse rounds reduce fixed-position bias."""
    if order not in ("alternating", "blocked"):
        raise ValueError("unknown sampling order")
    if samples < 3:
        raise ValueError("at least three samples required")
    schedule = []
    for group_index, group in enumerate(workload_groups(cases)):
        if order == "blocked":
            pairs = ((case, index) for case in group for index in range(samples))
        else:
            pairs = ((case, index) for index in range(samples)
                     for case in (group if index % 2 == 0 else list(reversed(group))))
        schedule.extend({"case_id": case["id"], "sample_index": index,
                         "workload_group": group_index} for case, index in pairs)
    return schedule


def benchmark_command(case: dict, args, reps: int) -> list[str]:
    # A rank wider than a socket cannot be bound by Open MPI: OpenMP pins its threads.
    spanning = getattr(args, "spanning_mpi_args", None) if case["threads"] > SOCKET_CORES else None
    return command_for(case, args.serial, args.mpi, args.launcher, spanning or args.mpi_args, reps,
                       serial_via_mpi=args.serial_launcher == "mpi", kernel_bench=getattr(args, "kernel_bench", None))


def run_campaign(cases: list[dict], args, run_dir: Path, manifest: dict) -> int:
    """Execute one invocation at a time, retaining partial results on failure/interrupt."""
    rows = [{"case": case, "status": "NOT_RUN", "calibrations": [], "samples": []}
            for case in cases]
    by_id = {row["case"]["id"]: row for row in rows}
    deadline = time.monotonic() + args.campaign_timeout
    manifest["execution_order"] = []
    schedule = sample_schedule(cases, args.samples, args.order)
    manifest["sample_schedule"] = schedule
    active_row = None

    def checkpoint():
        attach_speedups(rows)
        save_json(run_dir / "results.json", rows)
        write_csv(run_dir / "summary.csv", rows)
        if any(row.get("phase_summary") for row in rows):
            write_phase_csv(run_dir / "phases.csv", rows)
        save_json(run_dir / "manifest.json", manifest)

    def launch(row, phase, index, reps):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("campaign wall-clock budget exhausted")
        case = row["case"]
        suffix = f"cal{index}" if phase == "calibration" else f"sample{index}"
        entry = {"sequence": len(manifest["execution_order"]), "case_id": case["id"],
                 "phase": phase, "index": index, "reps": reps, "started_utc": utc_now(),
                 "status": "RUNNING"}
        manifest["execution_order"].append(entry)
        checkpoint()
        attempt = record_attempt(run_dir, case["id"] + "-" + suffix, case,
                                 benchmark_command(case, args, reps), min(args.timeout, remaining))
        attempt.update({"reps": reps, "sequence": entry["sequence"],
                        "started_utc": entry["started_utc"], "completed_utc": utc_now()})
        row["calibrations" if phase == "calibration" else "samples"].append(attempt)
        entry.update({"completed_utc": attempt["completed_utc"], "status": "RECORDED",
                      "log": attempt["log"]})
        checkpoint()  # Preserve failed attempts too, before validation can raise.
        try:
            check_attempt(case, attempt)
        except ValueError:
            entry["status"] = "FAIL"
            raise
        entry["status"] = "PASS"
        checkpoint()
        return attempt

    def calibrate(row):
        row["status"] = "RUNNING"
        reps = 1
        for index in range(2):
            attempt = launch(row, "calibration", index, reps)
            next_reps = min(args.max_reps, max(1, math.ceil(args.target_seconds / attempt["metrics"]["avg_s"])))
            if index == 1 or next_reps == reps:
                reps = next_reps
                break
            reps = next_reps
        row["reps"] = reps
        checkpoint()

    def sample(row, index):
        launch(row, "sample", index, row["reps"])
        if len(row["samples"]) == args.samples:
            row["summary"] = summarize(row["samples"])
            phase_summary = summarize_phases(row["samples"])
            if phase_summary:
                row["phase_summary"] = phase_summary
            case = row["case"]
            row["summary"]["median_GFLOPS"] = (2 * case["M"] * case["N"] * case["k"]
                                                  / row["summary"]["median_avg_s"] / 1e9)
            row["target_reached"] = all(a["metrics"]["avg_s"] * row["reps"]
                                         >= 0.9 * args.target_seconds for a in row["samples"])
            row["status"] = "PASS"
            print(f"PASS {case['id']} reps={row['reps']} median_s={row['summary']['median_avg_s']:.6g}", flush=True)
        checkpoint()

    result = 0
    try:
        checkpoint()
        for group_index, group in enumerate(workload_groups(cases)):
            if args.order == "blocked":
                for case in group:
                    active_row = by_id[case["id"]]
                    calibrate(active_row)
                    for index in range(args.samples):
                        sample(active_row, index)
            else:
                # Calibrate each configuration once, then retain its reps for all rounds.
                for case in group:
                    active_row = by_id[case["id"]]
                    calibrate(active_row)
                for entry in (item for item in schedule if item["workload_group"] == group_index):
                    active_row = by_id[entry["case_id"]]
                    sample(active_row, entry["sample_index"])
    except ValueError as exc:
        result = 1
        if active_row is not None:
            active_row.update({"status": "FAIL", "error": str(exc)})
            print(f"FAIL {active_row['case']['id']}: {exc}", flush=True)
        manifest["error"] = str(exc)
    except KeyboardInterrupt:
        result = 130
        manifest["error"] = "interrupted by user; partial samples preserved"
    finally:
        for row in rows:
            if row["status"] == "RUNNING":
                row["status"] = "INCOMPLETE"
        for entry in manifest["execution_order"]:
            if entry["status"] == "RUNNING":
                entry["status"] = "INTERRUPTED" if result == 130 else "INCOMPLETE"
        manifest.update({"completed_utc": utc_now(),
                         "completed_cases": sum(row["status"] == "PASS" for row in rows),
                         "failed_cases": sum(row["status"] == "FAIL" for row in rows),
                         "incomplete_cases": sum(row["status"] == "INCOMPLETE" for row in rows),
                         "not_run": sum(row["status"] == "NOT_RUN" for row in rows),
                         "status": "PASS" if all(row["status"] == "PASS" for row in rows)
                         else ("INTERRUPTED" if result == 130 else "FAIL")})
        checkpoint()
    print(f"{manifest['status']}; raw samples, calibration, manifest and summary retained in {run_dir}")
    return result if result else (0 if manifest["status"] == "PASS" else 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.set_defaults(mpi_args="--host localhost:4 --map-by slot:PE={threads} --bind-to core --report-bindings")
    parser.add_argument("--run", action="store_true", help="execute the selected plan on this host")
    parser.add_argument("--spanning-mpi-args", default=None, help="launcher arguments for a rank wider than one socket")
    parser.add_argument("--preset", choices=PRESETS, default="pilot")
    parser.add_argument("--dataset", choices=("legacy", "random", "zero", "cancellation"), default="random")
    parser.add_argument("--seed", type=uint64, default=20261022)
    parser.add_argument("--target-seconds", type=float, default=0.1, help="target 0.1–0.2 seconds of timed work per sample")
    parser.add_argument("--max-reps", type=positive_int, default=None,
                        help="default 1000; 5000000 for the kernel presets, whose calls can last microseconds")
    parser.add_argument("--campaign-timeout", type=positive_int, default=600, help="wall-clock budget in seconds")
    parser.add_argument("--serial-launcher", choices=("mpi", "direct"), default="mpi",
                        help="mpi binds the serial executable through the same launcher at -np 1; direct is historical mode")
    parser.add_argument("--samples", type=int, choices=range(3, 10), default=None,
                        help="fresh-process samples per case: default 5 diagnostic, 3 other presets")
    parser.add_argument("--order", choices=("alternating", "blocked"), default="alternating",
                        help="alternating: forward/reverse rounds per workload; blocked: all samples per case")
    parser.add_argument("--phase-timing", choices=PHASE_MODES, default="off",
                        help="MPI cases also run a separate instrumented batch: per-rank Bcast/kernel/Reduce "
                             "times; phases_sync adds grid barriers between phases. The ordinary timing is unchanged")
    args = parser.parse_args()
    if args.run and args.dry_run:
        parser.error("--run and --dry-run are mutually exclusive")
    if not 0.1 <= args.target_seconds <= 0.2:
        parser.error("--target-seconds must be in [0.1, 0.2]")
    if args.samples is None:
        args.samples = 5 if args.preset in ("diagnostic", "kernels-mpi", "kernels-k4-mpi", *KERNEL_PRESETS, *NODE_PRESETS) else 3
    if args.max_reps is None:
        args.max_reps = 5000000 if args.preset in KERNEL_PRESETS or args.preset.startswith(("final-", "ref-")) else 1000
    cases = build_plan(args.preset, args.seed, args.dataset)
    if args.phase_timing != "off":
        for case in cases:
            if case["kind"] == "mpi":
                case["env"] = {**case.get("env", {}), "CP_PHASE_TIMING": args.phase_timing}
    cap_bytes = {"kernels": 1024, "kernels-recheck": 1024, "kernels-k4": 2048, "kernels-k4-tune": 2048,
                 "kernels-k4-mpi": 2048, "kernels-rule": 2048, "node-numa": 2048, "node-grids": 2048,
                 "node-k4": 2048, "gpu-variants": 2048, "gpu-scale": 8192, "gpu-blocks": 8192, "gpu-48": 8192, "gpu-vs-cpu-48": 2048, "gpu-auto": 8192, "gpu-pad": 8192, "final-serial": 2048, "final-sizes": 16384, **{name: 16384 for name in FINAL_SIZES_PARTS}, "final-strong": 2048, "final-weak": 8192, "final-grids": 2048, **{name: 2048 for name in FINAL_GRIDS_PARTS},
                 "ref-reduce": 8192, "ref-reduce-tall": 16384, "ref-openblas-largek": 2048, "ref-openblas": 2048, "ref-mkl": 2048, "ref-openblas-core": 2048, "ref-mkl-core": 2048, "ref-gblas": 2048, "final-gpu": 8192, "final-gblas": 2048, "final-vs": 2048, "gpu-vs-cpu-auto": 2048, "gpu-vs-cpu": 2048,
                 "gpu-ranks": 2048}.get(args.preset, 128) * 1024**2
    core_limit = 20 if args.preset in NODE_PRESETS else 4
    for case in cases:
        if case["ranks"] > core_limit or case["ranks"] * case["threads"] > core_limit:
            parser.error(f"plan exceeds {core_limit} ranks/compute threads")
        if case["memory_estimate_bytes"] > cap_bytes:
            parser.error(f"estimated memory exceeds {cap_bytes // 1024**2} MiB")
        case["calibration_command"] = benchmark_command(case, args, 1)
        case["sample_command_template"] = benchmark_command(case, args, 1)
        case["sample_command_template"][(-3 if case["kind"] == "mpi" else -1)] = "<autotuned_reps>"
        case["environment"] = public_env(environment(case))
    run_dir = new_run(args.out, "bench" if args.run else "bench-plan")
    manifest = metadata(args, "benchmark", cases, executed=args.run)
    manifest.update({"schema_version": 2, "preset": args.preset, "samples_per_case": args.samples,
                     "serial_launcher": args.serial_launcher, "target_seconds": args.target_seconds,
                     "max_repetitions": args.max_reps, "max_calibration_calls_per_case": 2,
                     "campaign_timeout_s": args.campaign_timeout, "memory_cap_estimate_bytes": cap_bytes,
                     "memory_estimate_semantics": "conservative aggregate application-buffer estimate plus 16MiB/rank runtime reserve; actual MPI/Python/OS RSS not guaranteed",
                     "max_compute_threads": core_limit, "max_ranks": core_limit,
                     "scope": "bounded preliminary experiment; not final scaling or optimization evidence",
                     "sample_order": args.order, "phase_timing": args.phase_timing,
                     "phase_timing_semantics": "off" if args.phase_timing == "off" else
                     "after the ordinary batch, a second batch with the same reps records per-rank Bcast, kernel, "
                     "Reduce, barrier wait and iteration times; ordinary avg_s remains the primary measurement",
                     "sample_order_detail": "per workload, forward/reverse alternating rounds after calibration"
                     if args.order == "alternating" else "all samples per case immediately after its calibration",
                     "sample_schedule": sample_schedule(cases, args.samples, args.order),
                     "execution_order": [],
                     "quartiles": "inclusive linear interpolation of process-level samples; not a confidence interval",
                     "speedup_baselines": ["minimal serial", "same MPI/OpenMP executable at p=1,t=1"]})
    save_json(run_dir / "manifest.json", manifest)
    print(f"{args.preset}: {len(cases)} configurations, {args.samples} samples each; {run_dir}", flush=True)
    print(f"serial_launcher={args.serial_launcher}; order={args.order}; "
          f"max_estimated_memory_MiB={max(case['memory_estimate_bytes'] for case in cases) / 1024**2:.2f}", flush=True)
    if not args.run:
        print("PLANNED_NOT_EXECUTED: pass --run explicitly to execute on the current host.")
        return 0
    return run_campaign(cases, args, run_dir, manifest)


if __name__ == "__main__":
    sys.exit(main())
