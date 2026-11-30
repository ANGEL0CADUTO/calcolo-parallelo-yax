#!/usr/bin/env python3
"""Grafici della relazione, ricalcolati dalle misure in dati/.

Uso: python3 dati/grafici.py [NOME ...]
Scrive relazione/figures/<nome>.pdf. Senza argomenti li rifa' tutti.
Ogni grafico dichiara da quale campagna prende i dati (colonna "campagna" di misure.csv).
"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dati"
OUT = ROOT / "relazione" / "figures"
V15B, V17, V18, V19, V19B = "v15b", "v17", "v18", "v19", "v19b"
UNION = DATA / "taglie_e_debole.csv"

# Tavolozza categoriale di riferimento (dataviz, modo chiaro), in ordine fisso, mai ciclata.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
K_COLOR = {3: SERIES[0], 6: SERIES[1], 8: SERIES[2], 20: SERIES[3], 32: SERIES[4]}

plt.rcParams.update({
    "font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 9,
    "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def comma(value, _=None):
    """Numeri con la virgola decimale e senza zeri inutili."""
    text = ("%.3f" % value).rstrip("0").rstrip(".") if abs(value) < 1000 else "%d" % round(value)
    return text.replace(".", ",")


def log_axis(axis, which="y"):
    target = axis.yaxis if which == "y" else axis.xaxis
    target.set_major_formatter(FuncFormatter(comma))
    target.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- dati

PHASE_KEYS = {"fase_%s_s" % f: "ph_slowest_%s_median_s" % f for f in ("bcast", "kernel", "reduce", "wait", "iter")}
_SAMPLES = None


def campaign(name, keep=lambda preset, case: True):
    """[(serie, caso, [GFLOPS per campione], [tempi per fase per campione])], un elemento per caso ed esecuzione."""
    global _SAMPLES
    if _SAMPLES is None:
        _SAMPLES = list(csv.DictReader((DATA / "misure.csv").open()))
    groups = {}
    for r in _SAMPLES:
        if r["campagna"] != name:
            continue
        key = (r["esecuzione"], r["caso"])
        if key not in groups:
            case = {"id": r["caso"], "variant": r["variante"], "kind": r["tipo"]}
            for field, column in (("M", "M"), ("N", "N"), ("k", "k"), ("Pr", "Pr"), ("Pc", "Pc"),
                                  ("ranks", "processi"), ("threads", "thread")):
                case[field] = int(r[column])
            groups[key] = (r["serie"], case, [], [])
        groups[key][2].append(float(r["GFLOPS"]))
        if r["fase_kernel_s"]:
            groups[key][3].append({PHASE_KEYS[c]: float(r[c]) for c in PHASE_KEYS if r[c]})
    out = []
    for key in groups:  # l'ordine di misure.csv: esecuzioni in ordine di tempo, casi in ordine di manifesto
        preset, case, values, phases = groups[key]
        if keep(preset, case):
            out.append((preset, case, values, phases))
    return out


def med(values):
    return st.median(values)


LIMITS = {r["grandezza"]: float(r["valore"]) for r in csv.DictReader((DATA / "limiti.csv").open()) if r["dispositivo"] == "cpu"}
GPU_LIMITS = {r["grandezza"]: float(r["valore"]) for r in csv.DictReader((DATA / "limiti.csv").open()) if r["dispositivo"] == "gpu"}


def union():
    rows = list(csv.DictReader(UNION.open()))
    for r in rows:
        for key in ("M", "N", "k", "Pr", "Pc", "thread"):
            r[key] = int(r[key])
        for key in ("GFLOPS_mediana", "GFLOPS_min", "GFLOPS_max", "su_riferimento"):
            r[key] = float(r[key])
    return rows


BAND = LIMITS["lettura_nodo_GBps"]
PEAK = LIMITS["picco_nodo_GFLOPS"]


def save(fig, name):
    for ax in fig.axes:
        for target in (ax.xaxis, ax.yaxis):
            if isinstance(target.get_major_formatter(), matplotlib.ticker.ScalarFormatter):
                target.set_major_formatter(FuncFormatter(comma))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"))
    plt.close(fig)
    print("scritto", OUT / (name + ".pdf"))


# ---------------------------------------------------------------- grafici

def roofline_cpu():
    """Roofline del nodo con i punti misurati: 1 processo da 20 thread, taglie da 6000 in su."""
    rows = [r for r in union() if r["serie"] == "final-sizes" and r["thread"] == 20 and min(r["M"], r["N"]) >= 6000]
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    grid = [0.4 * 1.05 ** i for i in range(80)]
    ax.plot(grid, [min(PEAK, BAND * x) for x in grid], color=INK2, lw=1.4)
    ax.text(0.45, BAND * 0.45 * 1.25, "banda %s GB/s" % comma(round(BAND, 1)), color=INK2, rotation=33, fontsize=8)
    ax.text(5.5, PEAK * 1.06, "picco %s GFLOPS" % comma(round(PEAK)), color=INK2, fontsize=8)
    for k, color in K_COLOR.items():
        values = [r["GFLOPS_mediana"] for r in rows if r["k"] == k]
        x = k / 4
        ax.plot([x, x], [min(values), max(values)], color=color, lw=2.4, solid_capstyle="round")
        ax.plot([x], [med(values)], "o", color=color, ms=6, mec="white", mew=1)
        ax.annotate("k=%d" % k, (x, med(values)), xytext=(6, -10 if k == 32 else -4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.4, 12); ax.set_ylim(20, 1200)
    log_axis(ax, "x"); log_axis(ax, "y")
    ax.set_xlabel("intensità aritmetica k/4 (flop/byte)")
    ax.set_ylabel("GFLOPS")
    save(fig, "roofline_cpu")


def sizes():
    """GFLOPS al crescere di A, tre forme, 1 processo da 20 thread; tratteggio: limite di memoria."""
    rows = [r for r in union() if r["serie"] == "final-sizes" and r["thread"] == 20]
    shapes = (("M = N", lambda r: r["M"] == r["N"]), ("M = 3N", lambda r: r["M"] == 3 * r["N"]), ("N = 2M", lambda r: r["N"] == 2 * r["M"]))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    for ax, (title, test) in zip(axes, shapes):
        for k, color in K_COLOR.items():
            part = sorted((r for r in rows if r["k"] == k and test(r)), key=lambda r: r["M"] * r["N"])
            mib = [8 * r["M"] * r["N"] / 2**20 for r in part]
            ax.plot(mib, [r["GFLOPS_mediana"] for r in part], "-o", color=color, label="k=%d" % k)
            ax.axhline(min(PEAK, BAND * k / 4), color=color, lw=0.8, ls=(0, (3, 3)))
            old = [(m, r["GFLOPS_mediana"]) for m, r in zip(mib, part) if r["fonte"] == "v15b"]
            if old:
                ax.plot(*zip(*old), "o", ms=7, mfc="white", mec=color, mew=1.4)
        ax.axvline(26.2, color=MUTED, lw=0.8)
        ax.set_title(title, color=INK)
        ax.set_xscale("log"); ax.set_yscale("log")
        log_axis(ax, "x"); log_axis(ax, "y")
        ax.set_xlabel("dimensione di A (MiB)")
    axes[0].text(29, 1150, "L3 dei\ndue socket", fontsize=7, color=MUTED, va="top")
    axes[0].set_ylabel("GFLOPS")
    axes[0].set_ylim(40, 1300)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.16))
    save(fig, "sizes")


def kernels_core():
    """Un core, 4096×4096: seriale minimale e la scala dei kernel (v19)."""
    data = {}
    for preset, case, values, _ in campaign(V19, lambda p, c: c["M"] == 4096 and c["N"] == 4096 and p in ("final-serial", "kernels-recheck")):
        name = {"serial": "seriale minimale", "k1-legacy": "K1 di partenza", "k1-a64": "K1 allineato", "k2f-a64": "K2",
                "k3f-a64": "K3", "auto-a64": "automatica (K3 con blocchi in j)"}.get(case["variant"])
        if name:
            data[(name, case["k"])] = med(values)
    names = ["seriale minimale", "K1 di partenza", "K1 allineato", "K2", "K3", "automatica (K3 con blocchi in j)"]
    ks = sorted(K_COLOR)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        xs = [j + (i - (len(names) - 1) / 2) * width for j in range(len(ks))]
        ax.bar(xs, [data[(name, k)] for k in ks], width * 0.86, color=SERIES[i], label=name)
    ax.set_yscale("log"); log_axis(ax, "y")
    ax.set_xticks(range(len(ks)), ["k=%d" % k for k in ks])
    ax.set_ylabel("GFLOPS, un core")
    ax.set_ylim(0.8, 60)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", fontsize=7.5)
    save(fig, "kernels_core")


def strong():
    """Scalabilità forte, 8192×8192: speedup ed efficienza, thread e processi (v19)."""
    rows = campaign(V19, lambda p, c: p == "final-strong" and c["M"] == 8192)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for k in (3, 8, 32):
        base = med(next(v for _, c, v, _ in rows if c["k"] == k and c["Pr"] * c["Pc"] * c["threads"] == 1 and c["variant"] == "omp"))
        for variant, style, label in (("omp", "-o", "thread"), ("mpi", "--s", "processi")):
            part = sorted(((c["Pr"] * c["Pc"] * c["threads"], med(v)) for _, c, v, _ in rows if c["k"] == k and
                           (c["variant"] == variant or c["Pr"] * c["Pc"] * c["threads"] == 1)), key=lambda t: t[0])
            part = list(dict(part).items())
            cores = [p[0] for p in part]
            a1.plot(cores, [p[1] / base for p in part], style, color=K_COLOR[k], label="k=%d, %s" % (k, label), mfc="white" if variant == "mpi" else K_COLOR[k])
            a2.plot(cores, [100 * p[1] / base / p[0] for p in part], style, color=K_COLOR[k], mfc="white" if variant == "mpi" else K_COLOR[k])
    a1.plot([1, 20], [1, 20], color=MUTED, lw=0.8, ls=":")
    a1.axvline(10, color=MUTED, lw=0.8); a2.axvline(10, color=MUTED, lw=0.8)
    a1.text(10.4, 18, "secondo\nsocket", fontsize=7, color=MUTED, va="top")
    a1.set_xlabel("core"); a2.set_xlabel("core")
    a1.set_ylabel("speedup su un core"); a2.set_ylabel("efficienza (%)")
    a1.set_xticks([1, 2, 4, 8, 10, 16, 20]); a2.set_xticks([1, 2, 4, 8, 10, 16, 20]); a1.set_yticks([1, 5, 10, 15, 20])
    a2.set_ylim(0, 105)
    a1.legend(fontsize=7, loc="upper left")
    save(fig, "strong")


def weak():
    """Scalabilità debole: 4096×4096 per core (tabella definitiva)."""
    rows = [r for r in union() if r["serie"] == "final-weak"]
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for k in (3, 8, 32):
        for omp, style, label in ((True, "-o", "thread"), (False, "--s", "processi")):
            part = sorted(((r["Pr"] * r["Pc"] * r["thread"], r["GFLOPS_mediana"]) for r in rows if r["k"] == k and
                           ((r["Pr"] * r["Pc"] == 1) == omp or r["Pr"] * r["Pc"] * r["thread"] == 1)))
            ax.plot([p[0] for p in part], [p[1] for p in part], style, color=K_COLOR[k], label="k=%d, %s" % (k, label),
                    mfc=K_COLOR[k] if omp else "white")
    ax.axvline(10, color=MUTED, lw=0.8)
    ax.set_xticks([1, 2, 4, 8, 10, 16, 20])
    ax.set_xlabel("core"); ax.set_ylabel("GFLOPS")
    ax.set_yscale("log"); log_axis(ax, "y"); ax.set_ylim(8, 600)
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.14))
    save(fig, "weak")


def model_grid(M, N, ranks):
    grids = [(Pr, ranks // Pr) for Pr in range(1, ranks + 1) if ranks % Pr == 0]
    return min(grids, key=lambda g: (N * (g[0] - 1) + M * (g[1] - 1), g[0]))


def grids():
    """Le 16 griglie a 20 core per forma e k, rapporto con la migliore; riquadro: scelta del modello (v19)."""
    rows = campaign(V19, lambda p, c: p.startswith("final-grids"))
    series = [(M, N, k) for M, N in ((4096, 4096), (12288, 4096), (4096, 8192)) for k in (3, 8, 32)]
    configs = sorted({(c["Pr"], c["Pc"], c["threads"]) for _, c, _, _ in rows}, key=lambda g: (-g[2], g[0]))
    value = {((c["M"], c["N"], c["k"]), (c["Pr"], c["Pc"], c["threads"])): med(v) for _, c, v, _ in rows}
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blu", ["#0d3b73", "#2a78d6", "#cfe0f5", "#f7f9fc"])
    table = [[value[(s, g)] / max(value[(s, h)] for h in configs) for s in series] for g in configs]
    ax.imshow(table, cmap=cmap, vmin=0.4, vmax=1, aspect="auto")
    for i, g in enumerate(configs):
        for j, s in enumerate(series):
            ratio = table[i][j]
            ax.text(j, i, comma(round(ratio, 2)), ha="center", va="center", fontsize=7, color="white" if ratio < 0.75 else INK)
            if g == (*model_grid(s[0], s[1], 20), 1):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=SERIES[1], lw=1.8))
    ax.set_xticks(range(len(series)), ["%s\nk=%d" % ({(4096, 4096): "M=N", (12288, 4096): "M=3N", (4096, 8192): "N=2M"}[s[:2]], s[2]) for s in series])
    ax.set_yticks(range(len(configs)), ["%d×%d, %d thread" % g for g in configs])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("serie (lato minore 4096)")
    save(fig, "grids")


def phases():
    """Tempi per fase del processo più lento, 20 processi da un thread, k=32 (v19)."""
    rows = campaign(V19, lambda p, c: p.startswith("final-grids") and c["k"] == 32 and c["threads"] == 1)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)
    labels = (("ph_slowest_kernel_median_s", "kernel", SERIES[0]), ("ph_slowest_bcast_median_s", "Bcast di X", SERIES[1]),
              ("ph_slowest_reduce_median_s", "Reduce di Y", SERIES[2]))
    for ax, (M, N, title) in zip(axes, ((4096, 4096, "M = N"), (12288, 4096, "M = 3N"), (4096, 8192, "N = 2M"))):
        part = sorted(((c["Pr"], c["Pc"], p) for _, c, _, p in rows if (c["M"], c["N"]) == (M, N)), key=lambda t: t[0])
        names = ["%d×%d" % (r[0], r[1]) for r in part]
        bottom = [0.0] * len(part)
        for key, label, color in labels:
            height = [1e3 * med([s[key] for s in r[2]]) for r in part]
            ax.bar(names, height, 0.7, bottom=bottom, color=color, label=label, ec="white", lw=0.6)
            bottom = [b + h for b, h in zip(bottom, height)]
        chosen = "%d×%d" % model_grid(M, N, 20)
        ax.get_xticklabels()[names.index(chosen)].set_color(SERIES[1])
        ax.set_title("%s, %d×%d" % (title, M, N), color=INK)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("griglia Pr×Pc")
    axes[0].set_ylabel("ms per prodotto")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "phases")


def copy_y():
    """Guadagno della scrittura diretta di Y, 1 processo da 20 thread, nella stessa campagna (v18)."""
    rows = campaign(V18, lambda p, c: p == "ref-reduce" and c["threads"] == 20)
    by = {}
    for _, c, v, _ in rows:
        by.setdefault((c["M"], c["N"], c["k"]), {})[c["variant"]] = med(v)
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    shapes = sorted({s[:2] for s in by}, key=lambda s: s[0] * s[1])
    for i, shape in enumerate(shapes):
        ks = sorted(s[2] for s in by if s[:2] == shape)
        ax.plot(ks, [100 * (by[(*shape, k)]["direct"] / by[(*shape, k)]["reduce"] - 1) for k in ks], "-o",
                color=SERIES[i], label="%d×%d" % shape)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks([3, 8, 32]); ax.set_xlabel("k"); ax.set_ylabel("guadagno (%)")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "copy_y")


def roofline_gpu():
    """Roofline della Quadro RTX 5000 (v17): G1, G2, G3 con 256 thread per blocco a 4096×4096,
    e G3 con la sua regola dei blocchi a 6000×6000 (a 8192 G3 ha uno stato lento)."""
    band, peak = GPU_LIMITS["lettura_GBps"], GPU_LIMITS["picco_GFLOPS"]
    rows = campaign(V17, lambda p, c: p == "gpu-variants" and c["M"] == 4096)
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    grid = [0.4 * 1.05 ** i for i in range(80)]
    ax.plot(grid, [min(peak, band * x) for x in grid], color=INK2, lw=1.4)
    ax.text(0.45, band * 0.45 * 1.25, "banda %s GB/s" % comma(round(band)), color=INK2, rotation=33, fontsize=8)
    ax.text(2.6, peak * 1.07, "picco FP64 %s GFLOPS" % comma(round(peak)), color=INK2, fontsize=8)
    for i, name in enumerate(("g1", "g2", "g3")):
        part = sorted((c["k"], med(v)) for _, c, v, _ in rows if c["variant"] == name)
        ax.plot([k / 4 for k, _ in part], [g for _, g in part], "-o", color=SERIES[i], label=name.upper() + ", 256 thread per blocco")
    rule = sorted((c["k"], med(v)) for _, c, v, _ in campaign(V17, lambda p, c: p == "final-gpu" and (c["M"], c["N"]) == (6000, 6000)))
    ax.plot([k / 4 for k, _ in rule], [g for _, g in rule], "-D", color=SERIES[3], label="G3 con la sua regola, 6000×6000")
    for k in (3, 8, 32):
        ax.annotate("k=%d" % k, (k / 4, 12), ha="center", fontsize=7, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log"); log_axis(ax, "x"); log_axis(ax, "y")
    ax.set_xlim(0.4, 12); ax.set_ylim(10, 800)
    ax.set_xlabel("intensità aritmetica k/4 (flop/byte)"); ax.set_ylabel("GFLOPS")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "roofline_gpu")


def gpu_libraries():
    """G3 contro tre forme di cuBLAS (v19, seconda misura)."""
    rows = campaign(V19, lambda p, c: p == "ref-gblas")
    names = (("g3", "G3"), ("gblas", "dgemm, k righe"), ("gblasn", "dgemm, forma naturale"), ("gblasv", "dgemv per colonna"))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)
    for ax, k in zip(axes, (3, 8, 32)):
        for i, (name, label) in enumerate(names):
            part = sorted((c["M"], med(v)) for _, c, v, _ in rows if c["variant"] == name and c["k"] == k)
            ax.plot([m for m, _ in part], [g for _, g in part], "-o", color=SERIES[i], label=label)
        ax.set_title("k=%d" % k, color=INK)
        ax.set_xticks([2048, 4096, 6000, 8192], ["2048", "4096", "6000", "8192"])
        ax.set_xlabel("M = N")
        ax.set_yscale("log"); log_axis(ax, "y")
    axes[0].set_ylabel("GFLOPS"); axes[0].set_ylim(10, 500)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    save(fig, "gpu_libraries")


def gpu_vs_cpu():
    """Rapporto GPU/CPU, CPU con 20 thread, due passate (v19)."""
    rows = campaign(V19, lambda p, c: p == "final-vs")
    runs = {}
    for preset, c, v, _ in rows:
        runs.setdefault((c["M"], c["k"], c["variant"]), []).append(med(v))
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for i, size in enumerate((4096, 6000, 8192)):
        ks = sorted(K_COLOR)
        ratios = [[g / c for g, c in zip(runs[(size, k, "gpu-auto")], runs[(size, k, "cpu-auto")])] for k in ks]
        ax.plot(ks, [med(r) for r in ratios], "-o", color=SERIES[i], label="%d×%d" % (size, size))
        ax.vlines(ks, [min(r) for r in ratios], [max(r) for r in ratios], color=SERIES[i], lw=2.4, alpha=0.45)
    ax.axhline(1, color=MUTED, lw=0.9)
    ax.text(2.6, 1.06, "GPU più veloce", fontsize=7, color=MUTED)
    ax.text(2.6, 0.9, "CPU più veloce", fontsize=7, color=MUTED, va="top")
    ax.set_xticks(sorted(K_COLOR)); ax.set_xlabel("k"); ax.set_ylabel("GFLOPS GPU / GFLOPS CPU")
    ax.set_yscale("log"); log_axis(ax, "y"); ax.set_yticks([0.5, 1, 2, 3, 5])
    ax.legend(fontsize=7, loc="upper right")
    save(fig, "gpu_vs_cpu")


def cpu_library():
    """Il mio programma contro la forma migliore di dgemm di OpenBLAS, 4096×4096, 20 thread (v18 e v19)."""
    rows = campaign(V18, lambda p, c: p == "ref-openblas" and (c["M"], c["N"]) == (4096, 4096)) + \
        campaign(V19, lambda p, c: p == "ref-openblas-largek")
    by = {}
    for _, c, v, _ in rows:
        by.setdefault(c["k"], {})[c["variant"]] = med(v)
    ks = sorted(by)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(ks, [by[k]["auto"] for k in ks], "-o", color=SERIES[0], label="il mio programma")
    ax.plot(ks, [max(by[k]["openblasn"], by[k]["openblast"]) for k in ks], "-s", color=SERIES[1], label="OpenBLAS, forma migliore")
    ax.axvspan(2.5, 40, color=GRID, alpha=0.6, lw=0)
    ax.text(10, 650, "k della\nspecifica", ha="center", fontsize=7, color=INK2, va="top")
    ax.axhline(PEAK, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(4500, PEAK * 1.05, "picco", ha="right", fontsize=7, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log"); log_axis(ax, "x"); log_axis(ax, "y")
    ax.set_xticks([3, 8, 32, 64, 256, 1024, 4096])
    ax.set_xlabel("k"); ax.set_ylabel("GFLOPS"); ax.set_ylim(10, 900)
    ax.legend(fontsize=7, loc="lower center")
    save(fig, "cpu_library")


ALL = {f.__name__: f for f in (roofline_cpu, sizes, kernels_core, strong, weak, grids, phases, copy_y,
                               roofline_gpu, gpu_libraries, gpu_vs_cpu, cpu_library)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
