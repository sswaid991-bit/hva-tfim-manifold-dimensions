"""
make_figures.py -- all figures of the manuscript, generated from the saved JSON files.

    python make_figures.py

Reads (any that are missing are skipped):
    out_scaling_curve_g0.5, out_scaling_prereg3_g0.5, out_scaling_scandown_g0.5,
    out_scaling_prereg_g0.5, out_scaling_quick_g0.5
Writes  figures/fig_rank.pdf, figures/fig_success.pdf, figures/fig_depth.pdf (+ .png)

Nothing is typed in by hand: 1-F is RECOMPUTED from the stored theta with the
corrected reference state (gaussian_hva.ground_cov via the Hermitian matrix i*h),
so the older runs made with the defective reference are evaluated correctly.
"""
import glob, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gaussian_hva as G
from tangent_rank import spectrum

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.labelsize": 10, "legend.fontsize": 7.5, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
OUT = Path("figures"); OUT.mkdir(exist_ok=True)
DIRS = ["out_scaling_curve_g0.3", "out_scaling_curve_g0.8", "out_scaling_curve_g0.5", "out_scaling_prereg3_g0.5",
        "out_scaling_scandown_g0.5", "out_scaling_prereg_g0.5"]
MIN_STARTS = int(os.environ.get("MIN_STARTS", 48))   # configurations with fewer starts are ignored
_models = {}


def model(kind, bnd, N, g):
    key = (kind, bnd, N, g)
    if key not in _models:
        _models[key] = G.GaussianHVA(N, g, bnd, kind)
    return _models[key]


def load_all():
    """g -> {(kind, boundary, N, P): array of 1-F (recomputed from stored theta)}."""
    datas = {}
    for od in DIRS:
        for f in sorted(glob.glob(str(Path(od) / "*.json"))):
            if f.endswith("run_meta.json"):
                continue
            d = json.loads(Path(f).read_text())
            if len(d["starts"]) < MIN_STARTS:
                continue
            data = datas.setdefault(d["g"], {})
            key = (d["kind"], d["boundary"], d["N"], d["P"])
            if key in data:
                continue
            m = model(d["kind"], d["boundary"], d["N"], d["g"])
            data[key] = np.array([1.0 - m.fid(np.array(s["theta"])) for s in d["starts"]])
    return datas


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - h), min(1, c + h)


# ----------------------------------------------------------------------------
def fig_rank():
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, N in zip(axs, (8, 10)):
        d = N * N // 2
        series = [("tied", "open", r"open, tied ($k=2$)", "tab:red", "o"),
                  ("edge", "open", r"open, edge-aware ($k=4$)", "tab:green", "s"),
                  ("refl", "open", r"open, reflection-untied ($k=N$)", "tab:purple", "^"),
                  ("untied", "open", r"open, untied ($k=2N-1$)", "tab:blue", "v"),
                  ("tied", "periodic", r"periodic, tied ($k=2$)", "tab:orange", "D")]
        for kind, bnd, lab, col, mk in series:
            m = G.GaussianHVA(N, 0.5, bnd, kind)
            top = {"tied": 2 * (N * N // 4 + 6) if bnd == "open" else 2 * (N // 2 + 4),
                   "edge": 4 * (N * N // 8 + 4), "refl": N * (N // 2 + 3),
                   "untied": (2 * N - 1) * (N // 2 + 3)}[kind]
            Ps = sorted({max(1, int(round(x))) for x in np.linspace(1, top / m.npl, 14)})
            ns, rs = [], []
            for P in Ps:
                th = rng.uniform(0, 2 * np.pi, m.n_params(P))
                s = spectrum(m, th)
                ns.append(len(th)); rs.append(int((s > 1e-13 * s[0]).sum()))
            ax.plot(ns, rs, mk + "-", color=col, ms=3.5, lw=1, label=lab)
        ax.axhline(N * (N - 1), color="tab:blue", ls=":", lw=0.8)
        ax.axhline(d, color="k", ls=":", lw=0.8)
        ax.axhline(N, color="tab:orange", ls=":", lw=0.8)
        ax.set_xlabel(r"number of parameters $n_\theta$"); ax.set_ylabel("Jacobian rank")
        ax.set_title(rf"$N={N}$", fontsize=9)
        ax.set_xlim(0, None)
        if N == 8:
            ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_rank.pdf"); fig.savefig(OUT / "fig_rank.png"); plt.close(fig)
    print("saved fig_rank")


def fig_success(data):
    kinds = [("tied", "tied, $k{=}2$", "tab:red", "o"), ("zt_xe", "zt_xe, $k{=}3$", "tab:brown", "P"),
             ("edge", "edge, $k{=}4$", "tab:green", "s"), ("zt_xr", "zt_xr, $k{=}5/6$", "tab:cyan", "X"),
             ("ze_xr", "ze_xr, $k{=}6/7$", "tab:olive", "*"), ("refl", "refl, $k{=}N$", "tab:purple", "^")]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True, sharey=True)
    for i, N in enumerate((8, 10)):
        d = N * N // 2
        for j, level in enumerate((1e-6, 1e-9)):
            ax = axs[i, j]
            for kind, lab, col, mk in kinds:
                pts = sorted((P, v) for (k_, b_, N_, P), v in data.items() if k_ == kind and b_ == "open" and N_ == N)
                if not pts:
                    continue
                n = [P * model(kind, "open", N, 0.5).npl / d for P, _ in pts]
                fr = np.array([(v < level).mean() for _, v in pts])
                ci = np.array([wilson(int((v < level).sum()), len(v)) for _, v in pts])
                ax.errorbar(n, fr, yerr=[np.clip(fr - ci[:, 0], 0, None), np.clip(ci[:, 1] - fr, 0, None)], fmt=mk + "-", color=col, ms=3.5,
                            lw=0.9, elinewidth=0.6, capsize=1.5, label=lab)
            ax.axvline(1.0, color="k", ls=":", lw=0.8)
            ax.set_title(rf"$N={N}$, level $1-F<10^{{{int(np.log10(level))}}}$", fontsize=9)
            if i == 1:
                ax.set_xlabel(r"$n_\theta/d$,  $d=N^2/2$")
            if j == 0:
                ax.set_ylabel("fraction of 48 starts")
            ax.set_xlim(0.4, 1.7); ax.set_ylim(-0.03, 1.03)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(OUT / "fig_success.pdf"); fig.savefig(OUT / "fig_success.png"); plt.close(fig)
    print("saved fig_success")


def fig_depth(data):
    """Median 1-F versus P - N/2: a step between adjacent depths, not a slope."""
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    spec = [("refl", "open", "tab:purple", "^", "reflection-untied"),
            ("untied", "open", "tab:blue", "v", "untied"),
            ("tied", "periodic", "tab:orange", "D", "periodic tied")]
    done = set()
    for kind, bnd, col, mk, lab in spec:
        for N in sorted({N for (k, b, N, P) in data if k == kind and b == bnd}):
            pts = sorted((P - N // 2, np.median(v)) for (k, b, N_, P), v in data.items()
                         if (k, b, N_) == (kind, bnd, N) and abs(P - N // 2) <= 2)
            if len(pts) < 2:
                continue
            ax.plot([x for x, _ in pts], [max(m, 1e-15) for _, m in pts], mk + "-", color=col, ms=3.5, lw=0.7,
                    alpha=0.45 + 0.55 * min(1.0, N / 16), label=lab if (kind, bnd) not in done else None)
            done.add((kind, bnd))
    ax.axvline(0.0, color="k", ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel(r"$P-N/2$"); ax.set_ylabel(r"median $1-F$")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_depth.pdf"); fig.savefig(OUT / "fig_depth.png"); plt.close(fig)
    print("saved fig_depth")


def fig_g(datas):
    """Fraction of starts with 1-F < 1e-9 versus n/d for several couplings g (tied, edge-aware)."""
    gs = [g for g in (0.3, 0.5, 0.8) if g in datas]
    if len(gs) < 2:
        return
    cols = {0.3: "tab:blue", 0.5: "tab:red", 0.8: "tab:green"}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
    for i, N in enumerate((8, 10)):
        d = N * N // 2
        for j, (kind, lab) in enumerate((("tied", r"tied ($k{=}2$)"), ("edge", r"edge-aware ($k{=}4$)"))):
            ax = axs[i, j]
            for g in gs:
                pts = sorted((P, v) for (k_, b_, N_, P), v in datas[g].items()
                             if k_ == kind and b_ == "open" and N_ == N)
                if not pts:
                    continue
                npl = model(kind, "open", N, g).npl
                x = [P * npl / d for P, _ in pts]
                fr = np.array([(v < 1e-9).mean() for _, v in pts])
                ci = np.array([wilson(int((v < 1e-9).sum()), len(v)) for _, v in pts])
                ax.errorbar(x, fr, yerr=[np.clip(fr - ci[:, 0], 0, None), np.clip(ci[:, 1] - fr, 0, None)],
                            fmt="o-", color=cols[g], ms=3.5, lw=0.9, elinewidth=0.6, capsize=1.5, label=rf"$g={g}$")
            ax.axvline(1.0, color="k", ls=":", lw=0.8)
            ax.set_title(rf"$N={N}$, {lab}", fontsize=9)
            if i == 1:
                ax.set_xlabel(r"$n_\theta/d$,  $d=N^2/2$")
            if j == 0:
                ax.set_ylabel(r"fraction with $1-F<10^{-9}$")
            ax.set_xlim(0.55, 1.65); ax.set_ylim(-0.03, 1.03)
    axs[0, 0].legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_g.pdf"); fig.savefig(OUT / "fig_g.png"); plt.close(fig)
    print("saved fig_g")


if __name__ == "__main__":
    datas = load_all()
    print("loaded", {g: len(v) for g, v in datas.items()})
    fig_rank()
    if 0.5 in datas:
        fig_success(datas[0.5]); fig_depth(datas[0.5])
    fig_g(datas)
