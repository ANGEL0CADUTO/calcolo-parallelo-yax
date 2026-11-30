#!/usr/bin/env python3
"""Correctness suite with a time limit per case; a skipped check never counts as passed."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from harness import (REQUIRED_K, command_for, common_arguments, metadata, new_run,
                     record_attempt, save_json, utc_now, validate_case_metrics)


def build_suite(serial_only: bool = False, cuda: bool = False, blas: str | None = None) -> list[dict]:
    cases = []

    def add(kind, shape, k, *, dataset="random", seed=20261022, grid=(1, 1), threads=1,
            name="normal", args=None, env=None, expected="pass"):
        case = {"id": f"c{len(cases):03d}-{name}", "kind": kind, "M": shape[0], "N": shape[1],
                "k": k, "dataset": dataset, "seed": seed, "Pr": grid[0], "Pc": grid[1],
                "ranks": grid[0] * grid[1], "threads": threads, "reps": 2,
                "expected": expected}
        if args is not None:
            case["args"] = [str(value) for value in args]
        if env:
            case["env"] = env
        cases.append(case)

    # Required k plus generic values around common SIMD widths, all data families.
    for k in (*REQUIRED_K, 1, 5, 33):
        for dataset in ("legacy", "random", "zero", "cancellation"):
            add("serial", (13, 11), k, dataset=dataset)
    for shape in ((1, 1), (1, 17), (19, 1), (16, 16), (7, 23), (29, 5)):
        add("serial", shape, 8, name="shape")
    add("serial", (9, 7), 5, seed=0, name="seed-zero")
    add("serial", (9, 7), 5, seed=2**64 - 1, name="seed-max")

    if not serial_only:
        for k in (*REQUIRED_K, 1, 5, 33):
            for grid in ((1, 1), (1, 4), (4, 1), (2, 2)):
                add("mpi", (13, 11), k, grid=grid, name="ragged")
        # t=2 uses at most two ranks (p*t <= 4), including genuine hybrid execution.
        for dataset in ("legacy", "random", "zero", "cancellation"):
            for grid in ((1, 1), (1, 2), (2, 1)):
                add("mpi", (17, 9), 6, dataset=dataset, grid=grid, threads=2, name="hybrid")
        # Diagnostic phase timing must not change results, also with empty blocks.
        for mode in ("phases", "phases_sync"):
            for shape, grid in (((13, 11), (1, 4)), ((13, 11), (4, 1)), ((13, 11), (2, 2)),
                                ((1, 17), (2, 2))):
                add("mpi", shape, 8, grid=grid, name=f"{mode}", env={"CP_PHASE_TIMING": mode})
        for shape, grid in (((1, 1), (2, 2)), ((2, 3), (4, 1)), ((3, 2), (1, 4)),
                            ((1, 17), (2, 2)), ((19, 1), (2, 2)), ((16, 16), (2, 2))):
            add("mpi", shape, 5, grid=grid, name="empty-or-shape")

    # Every kernel variant through the whole program; the kernels themselves are
    # covered exhaustively by unit_core, here the integration is what matters.
    if not serial_only:
        for kernel, alloc in (("auto", "a64"), ("k1", "a64"), ("k1", "a2m"), ("k1", "legacy"), ("k1f", "a64"), ("k2m", "a64"),
                              ("k2f", "a64"), ("k2f", "a2m"), ("k3m", "a64"), ("k3f", "a64"), ("k3f", "legacy")):
            env = {"CP_KERNEL": kernel, "CP_ALLOC": alloc}
            name = f"{kernel}-{alloc}"
            for k in REQUIRED_K:
                add("mpi", (13, 11), k, grid=(2, 2), name=name, env=env)
                add("kernel", (25, 7), k, name=name, env=env)
            add("mpi", (13, 11), 5, grid=(1, 4), name=name, env=env)
            add("mpi", (13, 11), 33, grid=(4, 1), name=name, env=env)
            add("mpi", (17, 9), 6, grid=(2, 1), threads=2, name=name, env=env)
            add("mpi", (1, 1), 5, grid=(2, 2), name=name + "-empty", env=env)
            add("mpi", (3, 2), 5, grid=(1, 4), name=name + "-empty", env=env)
            add("kernel", (13, 11), 9, threads=2, name=name + "-t2", env=env)
        for rows in ("1", "3"):
            env = {"CP_KERNEL": "k2f", "CP_ALLOC": "a64", "CP_K2_ROWS": rows}
            add("mpi", (13, 11), 8, grid=(2, 2), name="k2f-rows" + rows, env=env)
            add("kernel", (25, 7), 20, name="k2f-rows" + rows, env=env)
        add("mpi", (13, 11), 8, grid=(2, 2), name="k3f-phases",
            env={"CP_KERNEL": "k3f", "CP_ALLOC": "a64", "CP_PHASE_TIMING": "phases"})
        # Cache blocks in j (K4): blocks of a few columns and the automatic size.
        for kernel in ("k2f", "k3f", "k2m", "k3m", "auto"):
            for block in ("1", "3", "auto"):
                env = {"CP_KERNEL": kernel, "CP_ALLOC": "a64", "CP_JBLOCK": block}
                name = f"{kernel}-jb{block}"
                for k in (3, 8, 32):
                    add("mpi", (13, 11), k, grid=(2, 2), name=name, env=env)
                    add("kernel", (25, 17), k, name=name, env=env)
                add("kernel", (13, 11), 9, threads=2, name=name + "-t2", env=env)

        # The automatic rule depends on the largest local block: few rows, so that thousands of
        # columns stay cheap. 8191 columns on two ranks are 4096 and 4095, and both must use k3f.
        automatic = {"CP_KERNEL": "auto"}
        for columns in (4095, 4096, 4097):
            for k in (3, 8, 32):
                add("kernel", (5, columns), k, name="auto-columns", env=automatic)
                add("mpi", (5, columns), k, name="auto-columns", env=automatic)
        # With nothing set the program must take the automatic kernel and the automatic blocks.
        for k in (3, 8, 32):
            add("kernel", (25, 17), k, name="default-path")
            add("kernel", (5, 4096), k, name="default-path-large")
            add("mpi", (13, 11), k, grid=(2, 2), name="default-path")
        # Without Pr and Pc the program builds the grid itself, before reading the kernel rule.
        for grid in ((2, 1), (2, 2)):
            add("mpi", (13, 11), 8, grid=grid, args=[13, 11, 8, 2], name="default-grid")
        # The grid is the one that moves the least data: many columns of A ask for columns of
        # processes, many rows for rows, and with equal amounts the rows are fewer.
        for shape, grid in (((5, 40), (1, 4)), ((40, 5), (4, 1)), ((12, 12), (1, 2)), ((9, 31), (1, 3))):
            add("mpi", shape, 8, grid=grid, args=[*shape, 8, 2], name="model-grid")
        # A row of one process is not summed; the diagnostic that still calls MPI_Reduce must
        # give the same results, on every kind of grid.
        for grid in ((1, 1), (2, 1), (4, 1), (1, 2), (2, 2)):
            for k in (3, 8, 33):
                add("mpi", (13, 11), k, grid=grid, name="reduce-always", env={"CP_REDUCE": "always"})
        add("mpi", (17, 9), 6, grid=(2, 1), threads=2, name="reduce-always-hybrid", env={"CP_REDUCE": "always"})
        add("mpi", (1, 1), 5, grid=(4, 1), name="reduce-always-empty", env={"CP_REDUCE": "always"})
        for mode in ("phases", "phases_sync"):
            add("mpi", (13, 11), 8, grid=(4, 1), name=f"reduce-always-{mode}", env={"CP_REDUCE": "always", "CP_PHASE_TIMING": mode})
        # k far above the specification, up to more columns of X than of A: the groups of four
        # columns of X become hundreds and the automatic blocks in j shrink to a few columns.
        for kernel, blocks in (("auto", {}), ("k1", {}), ("k2f", {"CP_JBLOCK": "auto"}), ("k3f", {"CP_JBLOCK": "auto"})):
            env = {"CP_KERNEL": kernel, **blocks}
            for k in (260, 1031):
                add("kernel", (25, 17), k, name=f"large-k-{kernel}", env=env)
                add("mpi", (13, 100), k, grid=(2, 2), name=f"large-k-{kernel}", env=env)
            add("kernel", (13, 100), 1031, threads=2, name=f"large-k-{kernel}-t2", env=env)
        # Who writes A first must not change the results.
        for init in ("main", "parallel"):
            add("mpi", (17, 9), 6, grid=(2, 1), threads=2, name=f"init-{init}", env={"CP_INIT": init})
            add("kernel", (13, 11), 9, threads=2, name=f"init-{init}", env={"CP_INIT": init})

        # Direct comparison with the minimal serial kernel, required by the specification:
        # data outside the project's generators, irregular grids, empty blocks, X that changes.
        def dist(shape, k, grid, *, data="mixed", threads=1, name="dist", env=None):
            add("dist", shape, k, dataset=data, grid=grid, threads=threads, name=name, env=env)
        for k in (*REQUIRED_K, 1, 5, 33):
            for grid in ((1, 1), (1, 4), (4, 1), (2, 2), (1, 3), (3, 1)):
                dist((13, 11), k, grid)
        for data in ("mixed", "cancel", "zero"):
            for grid in ((2, 2), (1, 4), (3, 1)):
                dist((17, 23), 8, grid, data=data, name=f"dist-{data}")
        for shape in ((1, 1), (1, 17), (19, 1), (2, 3), (3, 2), (16, 16), (37, 41)):
            for grid in ((2, 2), (4, 1), (1, 4)):
                dist(shape, 5, grid, name="dist-shape")
        for kernel, alloc in (("auto", "a64"), ("k1", "legacy"), ("k1f", "a64"), ("k2m", "a64"), ("k2f", "a64"),
                              ("k3m", "a64"), ("k3f", "a64"), ("k3f", "legacy")):
            env = {"CP_KERNEL": kernel, "CP_ALLOC": alloc}
            for k in REQUIRED_K:
                dist((37, 29), k, (2, 2), name=f"dist-{kernel}-{alloc}", env=env)
        for kernel in ("k2f", "k3f"):
            for block in ("1", "7", "auto"):
                env = {"CP_KERNEL": kernel, "CP_ALLOC": "a64", "CP_JBLOCK": block}
                for k in (3, 8, 32):
                    dist((37, 29), k, (2, 2), name=f"dist-{kernel}-jb{block}", env=env)
        for grid in ((1, 2), (2, 1)):
            dist((17, 9), 6, grid, threads=2, name="dist-hybrid")
        for grid in ((1, 1), (3, 1), (4, 1), (2, 2)):
            dist((37, 29), 8, grid, name="dist-reduce-always", env={"CP_REDUCE": "always"})
        for grid in ((2, 2), (1, 4)):
            dist((13, 100), 1031, grid, name="dist-large-k")
        for columns in (8190, 8191, 8192):
            add("mpi", (5, columns), 8, grid=(1, 2), name="auto-largest-block", env=automatic)
            dist((5, columns), 8, (1, 2), name="dist-auto-largest-block", env=automatic)

    # The GPU kernels, in a build with CUDA=1: shapes around the 256 threads of a block and
    # the 128 columns of g3, k around its 32 accumulators, grids sharing the card.
    if cuda:
        for kernel in ("g1", "g2", "g3"):
            env = {"CP_KERNEL": kernel}
            for shape in ((1, 1), (1, 17), (19, 1), (255, 7), (256, 7), (257, 9), (40, 127), (40, 128), (40, 129), (300, 300)):
                for k in (1, 3, 8):
                    add("kernel", shape, k, name=f"gpu-{kernel}-shape", env=env)
            for k in (*REQUIRED_K, 1, 2, 5, 31, 33, 40, 64, 65):
                add("kernel", (41, 29), k, name=f"gpu-{kernel}-k", env=env)
            for dataset in ("legacy", "random", "zero", "cancellation"):
                add("kernel", (41, 29), 8, dataset=dataset, name=f"gpu-{kernel}-data", env=env)
            for grid in ((1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (1, 4)):
                add("mpi", (37, 29), 8, grid=grid, name=f"gpu-{kernel}-grid", env=env)
                add("dist", (37, 29), 8, dataset="mixed", grid=grid, name=f"gpu-{kernel}-dist", env=env)
            add("mpi", (1, 1), 5, grid=(2, 2), name=f"gpu-{kernel}-empty", env=env)
            add("mpi", (3, 2), 5, grid=(1, 4), name=f"gpu-{kernel}-empty", env=env)
            add("mpi", (37, 29), 8, grid=(2, 2), name=f"gpu-{kernel}-phases", env={**env, "CP_PHASE_TIMING": "phases"})
            add("kernel", (7, 9), 3, name=f"gpu-{kernel}-no-blocks", env={**env, "CP_JBLOCK": "64"}, expected="reject")
            # Threads per block: below, at and above a warp, and the largest allowed.
            # g3 keeps up to 32 FP64 accumulators in registers: 1024 threads do not fit on every card.
            for block in ("1", "16", "31", "32", "33", "255", "512" if kernel == "g3" else "1024"):
                add("kernel", (300, 130), 8, name=f"gpu-{kernel}-block{block}", env={**env, "CP_GPU_BLOCK": block})
                add("kernel", (40, 200), 33, name=f"gpu-{kernel}-block{block}", env={**env, "CP_GPU_BLOCK": block})
            add("mpi", (37, 29), 8, grid=(2, 2), name=f"gpu-{kernel}-block-grid", env={**env, "CP_GPU_BLOCK": "32"})
            for bad in ("0", "-1", "1025", "x"):
                add("kernel", (7, 9), 3, name=f"gpu-{kernel}-bad-block", env={**env, "CP_GPU_BLOCK": bad}, expected="reject")
        # The threads per block of g3 left to the program, around the minimum of 64 and the
        # largest block, for the 5 units of the PC's card and the 48 of the department's.
        for rows in (63, 64, 65, 320, 321, 2560, 2561, 3024, 3025, 3073, 24576, 24577):
            add("kernel", (rows, 5), 3, name="gpu-g3-auto-block", env={"CP_KERNEL": "g3"})
        # 3121 rows in the largest block and 3120 in the others: a rank that chose with its
        # own rows would get another size on either card.
        for rows, grid in ((6241, (2, 1)), (6241, (1, 2)), (6241, (2, 2)), (9361, (3, 1))):
            add("mpi", (rows, 5), 3, grid=grid, name="gpu-g3-auto-block-grid", env={"CP_KERNEL": "g3"})
        # Empty rows in the copy of A, only g3. They hold NaN: a kernel that reads them, or that
        # takes a wrong distance between columns, fails the validation.
        for pad in ("1", "7", "8", "64", "4096", "65536"):
            for shape, k in (((300, 130), 8), ((40, 200), 33), ((1, 17), 3), ((257, 9), 1)):
                add("kernel", shape, k, name=f"gpu-g3-pad{pad}", env={"CP_KERNEL": "g3", "CP_GPU_PAD": pad})
        for dataset in ("legacy", "random", "zero", "cancellation"):
            add("kernel", (41, 29), 8, dataset=dataset, name="gpu-g3-pad-data", env={"CP_KERNEL": "g3", "CP_GPU_PAD": "8"})
        for grid in ((1, 1), (2, 2), (4, 1), (1, 4)):
            add("mpi", (37, 29), 8, grid=grid, name="gpu-g3-pad-grid", env={"CP_KERNEL": "g3", "CP_GPU_PAD": "8"})
            add("dist", (37, 29), 8, dataset="mixed", grid=grid, name="gpu-g3-pad-dist", env={"CP_KERNEL": "g3", "CP_GPU_PAD": "8"})
        add("mpi", (1, 1), 5, grid=(2, 2), name="gpu-g3-pad-empty", env={"CP_KERNEL": "g3", "CP_GPU_PAD": "8"})
        for bad in ("0", "-1", "65537", "x"):
            add("kernel", (7, 9), 3, name="gpu-g3-bad-pad", env={"CP_KERNEL": "g3", "CP_GPU_PAD": bad}, expected="reject")
        for kernel in ("g1", "g2"):
            add("kernel", (7, 9), 3, name=f"gpu-{kernel}-pad", env={"CP_KERNEL": kernel, "CP_GPU_PAD": "8"}, expected="reject")
        # dgemm of cuBLAS, the reference from a library: the same result on every shape, k and grid.
        for reference in ("gblas", "gblasn", "gblasv"):
            env = {"CP_KERNEL": reference}
            for shape in ((1, 1), (1, 17), (19, 1), (40, 127), (300, 300)):
                for k in (1, 3, 8):
                    add("kernel", shape, k, name=f"gpu-{reference}-shape", env=env)
            for k in (*REQUIRED_K, 1, 2, 5, 33, 64, 65):
                add("kernel", (41, 29), k, name=f"gpu-{reference}-k", env=env)
            for dataset in ("legacy", "random", "zero", "cancellation"):
                add("kernel", (41, 29), 8, dataset=dataset, name=f"gpu-{reference}-data", env=env)
            for grid in ((1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (1, 4)):
                add("mpi", (37, 29), 8, grid=grid, name=f"gpu-{reference}-grid", env=env)
                add("dist", (37, 29), 8, dataset="mixed", grid=grid, name=f"gpu-{reference}-dist", env=env)
            add("mpi", (1, 1), 5, grid=(2, 2), name=f"gpu-{reference}-empty", env=env)
            add("mpi", (3, 2), 5, grid=(1, 4), name=f"gpu-{reference}-empty", env=env)
            for setting, value in (("CP_GPU_BLOCK", "64"), ("CP_GPU_PAD", "8"), ("CP_JBLOCK", "64")):
                add("kernel", (7, 9), 3, name=f"gpu-{reference}-rejects", env={**env, setting: value}, expected="reject")
    elif not serial_only:
        for kernel in ("g1", "g2", "g3", "gblas", "gblasn", "gblasv"):
            add("kernel", (7, 9), 3, name=f"gpu-{kernel}-absent", env={"CP_KERNEL": kernel}, expected="reject")

    # dgemm of a BLAS library on the CPU, in a build with BLAS=<name>: the two forms, every
    # shape, k and grid, threads, and empty blocks, which must never reach the library.
    if blas:
        for reference in (blas + "n", blas + "t"):
            env = {"CP_KERNEL": reference}
            for shape in ((1, 1), (1, 17), (19, 1), (40, 127), (129, 40), (300, 300)):
                for k in (1, 3, 8):
                    add("kernel", shape, k, name=f"blas-{reference}-shape", env=env)
            for k in (*REQUIRED_K, 1, 2, 5, 33, 64, 260, 1031):
                add("kernel", (41, 29), k, name=f"blas-{reference}-k", env=env)
            for dataset in ("legacy", "random", "zero", "cancellation"):
                add("kernel", (41, 29), 8, dataset=dataset, name=f"blas-{reference}-data", env=env)
            for grid in ((1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (1, 4)):
                add("mpi", (37, 29), 8, grid=grid, name=f"blas-{reference}-grid", env=env)
                add("dist", (37, 29), 8, dataset="mixed", grid=grid, name=f"blas-{reference}-dist", env=env)
            add("mpi", (1, 1), 5, grid=(2, 2), name=f"blas-{reference}-empty", env=env)
            add("mpi", (3, 2), 5, grid=(1, 4), name=f"blas-{reference}-empty", env=env)
            add("mpi", (17, 9), 6, grid=(2, 1), threads=2, name=f"blas-{reference}-hybrid", env={**env, "CP_INIT": "parallel"})
            add("kernel", (13, 11), 9, threads=2, name=f"blas-{reference}-t2", env=env)
            for setting, value in (("CP_GPU_BLOCK", "64"), ("CP_GPU_PAD", "8"), ("CP_JBLOCK", "64"), ("CP_K2_ROWS", "3")):
                add("kernel", (7, 9), 3, name=f"blas-{reference}-rejects", env={**env, setting: value}, expected="reject")
    elif not serial_only:
        for kernel in ("openblasn", "openblast", "mkln"):
            add("kernel", (7, 9), 3, name=f"blas-{kernel}-absent", env={"CP_KERNEL": kernel}, expected="reject")

    if not serial_only:
        add("kernel", (7, 9), 3, name="gpu-block-on-cpu", env={"CP_KERNEL": "k2f", "CP_GPU_BLOCK": "64"}, expected="reject")
        add("kernel", (7, 9), 3, name="gpu-block-on-auto", env={"CP_GPU_BLOCK": "64"}, expected="reject")
        add("kernel", (7, 9), 3, name="gpu-pad-on-cpu", env={"CP_KERNEL": "k2f", "CP_GPU_PAD": "8"}, expected="reject")
        add("kernel", (7, 9), 3, name="gpu-pad-on-auto", env={"CP_GPU_PAD": "8"}, expected="reject")

    invalid = [("missing", []), ("extra", [7, 9, 3, 2, 99]),
               ("negative-M", [-1, 9, 3, 2]), ("negative-N", [7, -1, 3, 2]),
               ("zero-M", [0, 9, 3, 2]), ("zero-N", [7, 0, 3, 2]),
               ("zero-k", [7, 9, 0, 2]), ("zero-reps", [7, 9, 3, 0]),
               ("negative-reps", [7, 9, 3, -1]), ("nonnumeric", ["abc", 9, 3, 2]),
               ("trailing-junk", ["7x", 9, 3, 2]),
               ("integer-overflow", ["18446744073709551616", 9, 3, 2]),
               ("size-overflow", ["9223372036854775807", "9223372036854775807", 33, 2])]
    for kind in (("serial",) if serial_only else ("serial", "mpi", "kernel")):
        for name, args in invalid:
            add(kind, (7, 9), 3, name=name, args=args, expected="reject")
        for name, env in (("bad-data", {"CP_DATA": "unknown"}),
                          ("bad-seed", {"CP_SEED": "invalid"}),
                          ("negative-seed", {"CP_SEED": "-1"}),
                          ("seed-overflow", {"CP_SEED": "18446744073709551616"})):
            add(kind, (7, 9), 3, name=name, env=env, expected="reject")
    if not serial_only:
        add("mpi", (7, 9), 3, grid=(2, 2), name="bad-phase-mode",
            env={"CP_PHASE_TIMING": "always"}, expected="reject")
        for kind in ("mpi", "kernel"):
            for name, env in (("bad-kernel", {"CP_KERNEL": "k9"}), ("bad-alloc", {"CP_ALLOC": "a128"}),
                              ("bad-rows", {"CP_KERNEL": "k2f", "CP_K2_ROWS": "7"}),
                              ("rows-not-k2", {"CP_KERNEL": "k3f", "CP_K2_ROWS": "3"}),
                              ("rows-auto", {"CP_KERNEL": "auto", "CP_K2_ROWS": "3"}),
                              ("bad-jblock", {"CP_KERNEL": "k2f", "CP_JBLOCK": "0"}),
                              ("jblock-text", {"CP_KERNEL": "k3f", "CP_JBLOCK": "many"}),
                              ("jblock-not-k2", {"CP_KERNEL": "k1", "CP_JBLOCK": "64"}),
                              ("bad-init", {"CP_INIT": "both"}), ("bad-reduce", {"CP_REDUCE": "never"})):
                add(kind, (7, 9), 3, grid=(2, 2) if kind == "mpi" else (1, 1), name=name, env=env, expected="reject")
    if not serial_only:
        add("mpi", (7, 9), 3, grid=(1, 2), args=[7, 9, 3, 2, 2, 2],
            name="grid-mismatch", expected="reject")
        add("mpi", (7, 9), 3, args=[7, 9, 3, 2, 0, 1], name="grid-zero", expected="reject")
        add("mpi", (7, 9), 3, args=[7, 9, 3, 2, -1, 1], name="grid-negative", expected="reject")
        add("dist", (7, 9), 3, grid=(2, 2), dataset="unknown", name="dist-bad-data", expected="reject")
        add("dist", (7, 9), 3, grid=(1, 2), args=[7, 9, 3, 2, 2, 2], name="dist-grid-mismatch", expected="reject")
    return cases


def evaluate(case: dict, attempt: dict) -> tuple[bool, str]:
    if case["expected"] == "reject":
        # Signals, timeout and launcher failures cannot satisfy CLI rejection tests.
        code = attempt["exit_code"]
        ok = (code is not None and 0 < code < 128 and not attempt["timed_out"]
              and not attempt["launch_error"] and attempt.get("application_error", False))
        return ok, "rejected" if ok else "expected clean nonzero application rejection (CP_ERROR:)"
    if attempt["error"]:
        return False, attempt["error"]
    if attempt["metrics"]["validation"] != "PASS_FULL":
        return False, "small correctness case must receive PASS_FULL"
    try:
        validate_case_metrics(case, attempt["metrics"])
    except ValueError as exc:
        return False, str(exc)
    mode = case.get("env", {}).get("CP_PHASE_TIMING", "off")
    if case["kind"] == "mpi" and attempt["metrics"].get("phase_timing", "off") != mode:
        return False, f"phase_timing field differs from requested {mode}"
    phases = attempt.get("phases")
    if (phases is None) != (mode == "off") or (phases and (phases["mode"] != mode or
                                                          phases["summary"]["ph_ranks"] != case["ranks"])):
        return False, "phase timing output inconsistent with request"
    return True, "PASS_FULL"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--serial-only", action="store_true", help="explicit partial suite; no MPI checks claimed")
    parser.add_argument("--cuda", action="store_true", help="also the GPU kernels; needs a build with CUDA=1")
    parser.add_argument("--blas", default=None, help="also the BLAS references of this name; needs a build with BLAS=name")
    args = parser.parse_args()
    cases = build_suite(args.serial_only, args.cuda, args.blas)
    for case in cases:
        case["command"] = command_for(case, args.serial, args.mpi, args.launcher, args.mpi_args,
                                      kernel_bench=args.kernel_bench, dist_test=args.dist_test)
    run_dir = new_run(args.out, "check-plan" if args.dry_run else "check")
    manifest = metadata(args, "correctness", cases, executed=not args.dry_run)
    manifest["scope"] = "SERIAL_ONLY_PARTIAL" if args.serial_only else "SERIAL_AND_MPI"
    manifest["max_requested_compute_threads"] = max(case["ranks"] * case["threads"] for case in cases)
    save_json(run_dir / "manifest.json", manifest)
    print(f"{len(cases)} cases; results: {run_dir}", flush=True)
    if args.dry_run:
        print("PLANNED_NOT_EXECUTED: no correctness program has been run.")
        return 0
    results = []
    for case in cases:
        attempt = record_attempt(run_dir, case["id"], case, case["command"], args.timeout)
        ok, detail = evaluate(case, attempt)
        attempt.update({"case_id": case["id"], "passed": ok, "detail": detail})
        results.append(attempt)
        save_json(run_dir / "results.json", results)
        print(f"{'PASS' if ok else 'FAIL'} {case['id']} {detail}", flush=True)
        # A launch failure invalidates subsequent negative tests; stop promptly.
        if attempt["launch_error"] or attempt["timed_out"]:
            break
    failed = sum(not result["passed"] for result in results)
    not_run = len(cases) - len(results)
    manifest.update({"status": "PASS" if failed == 0 and not_run == 0 else "FAIL",
                     "completed_utc": utc_now(), "passed": len(results) - failed,
                     "failed": failed, "not_run": not_run})
    save_json(run_dir / "manifest.json", manifest)
    print(f"{manifest['status']}: {manifest['passed']} passed, {failed} failed, {not_run} not run ({manifest['scope']}).")
    return 0 if manifest["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
