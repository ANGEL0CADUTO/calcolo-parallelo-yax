"""Shared stdlib-only helpers. Commands are argv arrays, never shell strings."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import socket
import subprocess
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_K = (3, 6, 8, 20, 32)
AFFINITY_KEYS = ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND", "OMP_DYNAMIC",
                 "OMP_WAIT_POLICY", "GOMP_CPU_AFFINITY", "KMP_AFFINITY",
                 "SLURM_CPU_BIND", "SLURM_CPUS_PER_TASK")


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise ValueError("must be a positive integer")
    return value


def uint64(text: str) -> int:
    value = int(text)
    if not 0 <= value <= 2**64 - 1:
        raise ValueError("must be in [0, 2^64-1]")
    return value


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def new_run(parent: Path, kind: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = parent.resolve() / f"{kind}-{stamp}-{uuid.uuid4().hex[:8]}"
    target.mkdir(parents=True, exist_ok=False)
    (target / "logs").mkdir()
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_process(command: list[str], env: dict[str, str], timeout: float,
                cwd: Path = ROOT) -> dict:
    """Kill the process group on timeout, including local MPI descendants."""
    started = time.monotonic()
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, errors="replace",
                                   start_new_session=True)
    except OSError as exc:
        return {"command": command, "exit_code": None, "timed_out": False,
                "launch_error": str(exc), "stdout": "", "stderr": "",
                "wall_s": time.monotonic() - started}
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise
    return {"command": command, "exit_code": process.returncode, "timed_out": timed_out,
            "launch_error": None, "stdout": stdout, "stderr": stderr,
            "wall_s": time.monotonic() - started}


def metrics(stdout: str) -> dict:
    """Require explicit numerical validation; absence/skip is never success."""
    pairs = re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", stdout)
    values = dict(pairs)
    statuses = [value for key, value in pairs if key == "validation"]
    if not statuses or any(value not in ("PASS_FULL", "PASS_SAMPLED") for value in statuses):
        raise ValueError("missing, skipped or failed numerical validation")
    for key in ("avg_s", "GFLOPS", "checksum", "max_scaled_error"):
        try:
            value = float(values[key])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"missing or invalid {key}") from exc
        if not math.isfinite(value):
            raise ValueError(f"non-finite {key}")
        values[key] = value
    if values["avg_s"] <= 0 or values["GFLOPS"] < 0:
        raise ValueError("invalid elapsed time or throughput")
    if not 0 <= values["max_scaled_error"] <= 1:
        raise ValueError("max_scaled_error outside accepted [0,1] bound")
    # Preserve a weaker status if a program prints initial and final validations.
    values["validation"] = "PASS_SAMPLED" if "PASS_SAMPLED" in statuses else "PASS_FULL"
    return values


PHASE_MODES = ("off", "phases", "phases_sync")


def phase_metrics(stdout: str) -> dict | None:
    """Parse optional PHASE_RANK/PHASE_SUMMARY lines; None when phase timing is off."""
    ranks, summaries = [], []
    for line in stdout.splitlines():
        kind = line.split(" ", 1)[0]
        if kind not in ("PHASE_RANK", "PHASE_SUMMARY"):
            continue
        values = {}
        for key, text in re.findall(r"\b(ph_[a-z_]+)=([^\s]+)", line):
            if key == "ph_mode":
                values[key] = text
                continue
            number = float(text)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"invalid phase value {key}={text}")
            values[key] = int(number) if key in ("ph_rank", "ph_row", "ph_col", "ph_mloc",
                                                 "ph_nloc", "ph_reps", "ph_ranks") else number
        (ranks if kind == "PHASE_RANK" else summaries).append(values)
    if not ranks and not summaries:
        return None
    if len(summaries) != 1:
        raise ValueError("phase timing requires exactly one PHASE_SUMMARY line")
    summary = summaries[0]
    if len(ranks) != summary.get("ph_ranks") or sorted(r["ph_rank"] for r in ranks) != list(range(len(ranks))):
        raise ValueError("phase timing rank lines incomplete")
    if any(r["ph_mode"] != summary["ph_mode"] or r["ph_reps"] != summary["ph_reps"] for r in ranks):
        raise ValueError("phase timing lines disagree on mode or repetitions")
    return {"mode": summary["ph_mode"], "ranks": sorted(ranks, key=lambda r: r["ph_rank"]),
            "summary": summary}


def automatic_kernel(k: int, columns: int) -> str:
    """The rule of CP_KERNEL=auto, repeated here so that the program is checked against it."""
    return "k3f" if columns >= 4096 or k % 4 else "k2f"


def largest_local_columns(case: dict) -> int:
    """Columns of the first block of the grid, the largest: every rank chooses with these."""
    parts = case.get("Pc", 1)
    return case["N"] // parts + (case["N"] % parts != 0)


def largest_local_rows(case: dict) -> int:
    """Rows of the first block of the grid, the largest: every rank chooses with these."""
    parts = case.get("Pr", 1)
    return case["M"] // parts + (case["M"] % parts != 0)


def automatic_gpu_block(rows: int, units: int) -> int:
    """The threads per block of g3 by default, repeated here so that the program is checked against it."""
    per_unit = max(1, -(-rows // (units * 512)))
    return max(64, -(-rows // (units * per_unit)))


def expected_reduce(case: dict) -> str:
    """What the program must report about the sum of Y along the rows of the grid: skipped
    when a row has one process, unless the diagnostic asks for MPI_Reduce anyway."""
    always = case.get("env", {}).get("CP_REDUCE", "auto") == "always"
    return "skipped" if case["Pc"] == 1 and not always else "mpi"


def validate_case_metrics(case: dict, values: dict, repetitions: int | None = None) -> None:
    """Do not attribute a valid result from another workload to this case."""
    expected_numbers = {key: case[key] for key in ("M", "N", "k", "threads", "seed")}
    expected_reps = repetitions if repetitions is not None else case.get("reps")
    if expected_reps is not None:
        expected_numbers["reps"] = expected_reps
    distributed = case["kind"] in ("mpi", "dist")
    if distributed:
        expected_numbers.update({"p": case["ranks"], "threads_min": case["threads"],
                                 "threads_max": case["threads"]})
    for key, expected in expected_numbers.items():
        try:
            actual = int(values[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"missing or invalid workload field {key}") from exc
        if actual != expected:
            raise ValueError(f"reported {key}={actual} differs from requested {expected}")
    expected_strings = {"dataset": case["dataset"],
                        "kernel": {"serial": "serial_minimal", "kernel": "kernel_bench",
                                   "dist": "dist_vs_serial"}.get(case["kind"], "mpi2d_omp"),
                        "timing_scope": "bcast_kernel_reduce" if distributed else "kernel_only"}
    requested = case.get("env", {})
    kernel = requested.get("CP_KERNEL", "auto")
    if case["kind"] != "serial":
        expected_strings["local_kernel"] = (automatic_kernel(case["k"], largest_local_columns(case)) if kernel == "auto"
                                            else kernel)
    if "CP_ALLOC" in requested:
        expected_strings["alloc"] = requested["CP_ALLOC"]
    if "CP_INIT" in requested:
        expected_strings["init"] = requested["CP_INIT"]
    if "CP_GPU_BLOCK" in requested:
        expected_strings["gpu_block"] = requested["CP_GPU_BLOCK"]
    elif kernel.startswith("g") and case["kind"] != "dist":
        units = int(values.get("gpu_units", 0))
        if units < 1:
            raise ValueError("GPU kernel without the units of the card")
        expected_strings["gpu_block"] = ("0" if kernel.startswith("gblas") else
                                         str(automatic_gpu_block(largest_local_rows(case), units)) if kernel == "g3" else "256")
    if kernel.startswith("g") and case["kind"] != "dist":
        expected_strings["gpu_pad"] = requested.get("CP_GPU_PAD", "0")
    if case["kind"] == "mpi":
        expected_strings["reduce"] = expected_reduce(case)
    if "CP_K2_ROWS" in requested and str(values.get("k2_rows")) != requested["CP_K2_ROWS"]:
        raise ValueError(f"reported k2_rows differs from requested {requested['CP_K2_ROWS']}")
    if case["kind"] != "serial":
        block, reported = requested.get("CP_JBLOCK", "auto" if kernel == "auto" else "off"), str(values.get("j_block"))
        matches = {"off": reported == "0", "auto": reported.isdigit() and int(reported) >= 1}.get(block, reported == block)
        if not matches:
            raise ValueError(f"reported j_block={reported} differs from requested {block}")
    # Copies to and from the card are excluded from the time, so they must have been counted.
    if kernel.startswith("g") and case["kind"] != "dist" and float(values.get("transfer_s", 0)) <= 0:
        raise ValueError("GPU kernel without measured transfers")
    if distributed:
        expected_strings["grid"] = f"{case['Pr']}x{case['Pc']}"
    for key, expected in expected_strings.items():
        if values.get(key) != expected:
            raise ValueError(f"reported {key} absent or differs from requested {expected}")


def command_for(case: dict, serial: Path, mpi: Path, launcher: str, mpi_args: str,
                repetitions: int | None = None, *, serial_via_mpi: bool = False,
                kernel_bench: Path | None = None, dist_test: Path | None = None) -> list[str]:
    args = case.get("args")
    if args is None:
        args = [str(case[key]) for key in ("M", "N", "k")]
        args.append(str(repetitions if repetitions is not None else case.get("reps", 2)))
        if case["kind"] in ("mpi", "dist"):
            args += [str(case["Pr"]), str(case["Pc"])]
    if case["kind"] == "kernel":
        return [str((kernel_bench or ROOT / "kernel_bench").resolve()), *args]
    if case["kind"] == "serial" and not serial_via_mpi:
        return [str(serial.resolve()), *args]
    # Only two documented substitutions; no shell interpolation or execution.
    extras = [part.replace("{threads}", str(case["threads"]))
              .replace("{ranks}", str(case["ranks"])) for part in shlex.split(mpi_args)]
    binary = {"serial": serial, "dist": dist_test or ROOT / "dist_vs_serial"}.get(case["kind"], mpi)
    ranks = 1 if case["kind"] == "serial" else case["ranks"]
    return [launcher, *extras, "-np", str(ranks), str(binary.resolve()), *args]


def environment(case: dict) -> dict[str, str]:
    env = os.environ.copy()
    env.update({"CP_DATA": case.get("dataset", "random"),
                "CP_SEED": str(case.get("seed", 20261022)),
                "OMP_NUM_THREADS": str(case.get("threads", 1)), "OMP_DYNAMIC": "FALSE"})
    env.setdefault("OMP_PLACES", "cores")
    env.setdefault("OMP_PROC_BIND", "close")
    # An inherited diagnostic mode or kernel must not silently alter an ordinary case.
    env["CP_PHASE_TIMING"] = "off"
    for key in ("CP_KERNEL", "CP_ALLOC", "CP_K2_ROWS", "CP_JBLOCK", "CP_INIT", "CP_GPU_BLOCK", "CP_GPU_PAD", "CP_REDUCE"):
        env.pop(key, None)
    env.update(case.get("env", {}))
    return env


def public_env(env: dict[str, str]) -> dict[str, str | None]:
    # Deliberately do not serialize unrelated environment variables or secrets.
    return {key: env.get(key) for key in (*AFFINITY_KEYS, "CP_DATA", "CP_SEED", "CP_PHASE_TIMING",
                                          "CP_KERNEL", "CP_ALLOC", "CP_K2_ROWS", "CP_JBLOCK", "CP_INIT", "CP_GPU_BLOCK", "CP_GPU_PAD", "CP_REDUCE")}


def record_attempt(run_dir: Path, label: str, case: dict, command: list[str], timeout: float) -> dict:
    env = environment(case)
    result = run_process(command, env, timeout)
    stdout, stderr = result.pop("stdout"), result.pop("stderr")
    log_path = run_dir / "logs" / f"{label}.txt"
    with log_path.open("x") as handle:
        handle.write("COMMAND " + shlex.join(command) + "\nSTDOUT\n" + stdout)
        handle.write("\nSTDERR\n" + stderr)
    result.update({"label": label, "log": str(log_path.relative_to(run_dir)),
                   "environment": public_env(env), "timeout_s": timeout, "metrics": None,
                   "application_error": bool(re.search(r"\bCP_ERROR:", stderr))})
    if result["exit_code"] == 0 and not result["timed_out"] and not result["launch_error"]:
        try:
            result["metrics"] = metrics(stdout)
            result["phases"] = phase_metrics(stdout)
            result["error"] = None
        except ValueError as exc:
            result["error"] = str(exc)
    else:
        result["error"] = (result["launch_error"] or
                           ("timeout" if result["timed_out"] else "nonzero exit status"))
    return result


def numa_policy() -> str | None:
    """Memory policy inherited by this process and its children, e.g. bind:0 under numactl --membind=0."""
    try:
        with open("/proc/self/numa_maps") as handle:
            return handle.readline().split()[1]
    except (OSError, IndexError):
        return None


def metadata(args, kind: str, cases: list[dict], executed: bool) -> dict:
    source_paths = [ROOT / "Makefile", *sorted((ROOT / "src").glob("*")),
                    *sorted((ROOT / "scripts").glob("*.py"))]
    binaries = {}
    for label, path in (("serial", args.serial), ("mpi", args.mpi), ("kernel_bench", args.kernel_bench),
                        ("dist_test", args.dist_test)):
        binaries[label] = {"path": str(path.resolve()),
                           "sha256": sha256(path) if path.is_file() else None}
    probes = {}
    # These are environment probes, not claims about the compiler used for a binary.
    for name, command in (("cc_available", shlex.split(args.compiler) + ["--version"]),
                          ("mpicc_available", [args.mpicc, "--version"]),
                          ("mpi_launcher", [args.launcher, "--version"])):
        probe = run_process(command, os.environ.copy(), 5)
        probes[name] = {"command": command, "exit_code": probe["exit_code"],
                        "version_output": (probe["stdout"] + probe["stderr"])[:8000],
                        "launch_error": probe["launch_error"], "timed_out": probe["timed_out"]}
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    return {"schema_version": 1, "kind": kind, "created_utc": utc_now(),
            "status": "RUNNING" if executed else "PLANNED_NOT_EXECUTED",
            "hostname": socket.gethostname(), "platform": platform.platform(),
            "python": platform.python_version(), "precision": "FP64",
            "commands_executed": executed, "cases": cases, "binaries": binaries,
            "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_paths if p.is_file()},
            "toolchain_probes": probes, "build_command_user_reported": args.build_command,
            "binary_build_provenance": "unverified; available tool versions do not prove binary provenance",
            "affinity_environment_inherited": public_env(os.environ),
            "driver_allowed_logical_cpus": affinity, "numa_policy_inherited": numa_policy(),
            "launcher": args.launcher,
            "mpi_args": shlex.split(args.mpi_args), "timeout_per_process_s": args.timeout,
            "timing_definition": "serial avg_s; MPI max across ranks of mean timed invocation; includes Bcast/local product/Reduce",
            "excluded_from_timing": ["allocation", "preprocessing", "validation", "I/O", "MPI startup"],
            "hardware_provenance": "hostname observed; CPU topology and contention not inferred"}


def common_arguments(parser) -> None:
    parser.add_argument("--serial", type=Path, default=ROOT / "serial")
    parser.add_argument("--mpi", type=Path, default=ROOT / "mpi2d_omp")
    parser.add_argument("--kernel-bench", type=Path, default=ROOT / "kernel_bench")
    parser.add_argument("--dist-test", type=Path, default=ROOT / "dist_vs_serial")
    parser.add_argument("--launcher", default="mpirun", help="local launcher executable (no shell)")
    parser.add_argument("--mpi-args", default="", help="shlex arguments; {threads}/{ranks} substituted per case")
    parser.add_argument("--timeout", type=positive_int, default=20, help="seconds per launched process group")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--compiler", default="cc", help="compiler probe, not a build provenance assertion")
    parser.add_argument("--mpicc", default="mpicc")
    parser.add_argument("--build-command", default=None, help="exact command used to build, recorded as user-reported")
    parser.add_argument("--dry-run", action="store_true", help="write plan/manifest without running kernels")
