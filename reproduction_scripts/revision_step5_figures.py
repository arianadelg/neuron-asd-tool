# -*- coding: utf-8 -*-
"""
Step 5: Generate publication-grade Figures 1, 2, and 3 (300 dpi PNG + JPG)
from the unified v1.0 (td_centred, 11-channel ROI) results.
Saves into both `Revision_ds006780/revision_final/figures/` and `Enviar_Revisado/`.
"""
import json
import pickle
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\arian\Desktop\ARTICULOS_REVISION\NEURON\NeuroInformatics")
OUT_FIG = ROOT / "Revision_ds006780" / "revision_final" / "figures"
ENV_REV = ROOT / "Enviar_Revisado"
OUT_FIG.mkdir(parents=True, exist_ok=True)
ENV_REV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
})


def save_both(fig, stem: str):
    for folder in (OUT_FIG, ENV_REV):
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(folder / f"{stem}.jpg", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] Saved {stem}.png and {stem}.jpg (300 dpi)", flush=True)


def make_figure1():
    """Figure 1: Per-subject distance to TD reference before vs after leading single modulation (td_centred, 11-ch ROI)."""
    sh = pickle.load(open(ROOT / "Revision_ds006780" / "sheffield_tables" / "sheffield_td_centred.pkl", "rb"))
    rows = []
    for r in sh["results"]:
        sub = r["sub"]
        d0 = float(r["d0"])
        if r["singles"]:
            gain = float(r["singles"][0][2])
            d1 = max(0.0, d0 - gain)
            eff = True
        else:
            d1 = d0
            eff = False
        rows.append((sub, d0, d1, eff))
    # Sort ascending so largest d0 appears at the top of y-axis
    rows.sort(key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ys = np.arange(len(rows))
    for y, (sub, d0, d1, eff) in enumerate(rows):
        if eff:
            ax.plot([d1, d0], [y, y], color="#C5C9CE", lw=2.4, zorder=1)
            ax.scatter([d0], [y], color="#B03A2E", s=44, zorder=3)
            ax.scatter([d1], [y], color="#1E7B47", s=44, zorder=4)
        else:
            ax.scatter([d0], [y], facecolors="white", edgecolors="#B03A2E", linewidths=1.8, s=46, zorder=3)

    # Dummy legend handles
    ax.scatter([], [], color="#B03A2E", s=44, label="before modulation")
    ax.scatter([], [], color="#1E7B47", s=44, label="after leading modulation (predicted, n = 25)")
    ax.scatter([], [], facecolors="white", edgecolors="#B03A2E", linewidths=1.8, s=46,
               label="no effective single modulation (below noise floor, n = 3)")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
    ax.set_xlabel("distance to TD reference (L2 over five bands, dB)")
    ax.grid(axis="x", linestyle=":", alpha=0.55)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    fig.tight_layout()
    save_both(fig, "Figure1")


def make_figure2():
    """Figure 2: (A) TD-reference precision vs k, (B) Putative E/I class agreement vs k,
    (C) Within-recording test-retest ICC of the aperiodic exponent vs window length (30-180 s)."""
    ks = np.array([3, 6, 12, 20])
    # Exact Table 3 values (Sheffield ORDA native reference, 11-ch ROI, 200 subsets)
    nat_mean = np.array([1.333, 1.330, 1.332, 1.330])
    nat_lo   = np.array([1.136, 1.208, 1.257, 1.296])
    nat_hi   = np.array([1.509, 1.447, 1.408, 1.368])
    nat_agr  = np.array([65.4, 74.7, 80.5, 87.0])

    # Exact Section 3.8 values (Sheffield ORDA common average reference sensitivity)
    car_mean = np.array([1.362, 1.372, 1.368, 1.372])
    car_half = np.array([0.584, 0.411, 0.229, 0.131]) / 2.0
    car_lo   = car_mean - car_half
    car_hi   = car_mean + car_half
    car_agr  = np.array([63.3, 70.6, 77.8, 86.3])

    # SFARI ds006780 replication (from ds006780_summary.json)
    sf_sum = json.load(open(ROOT / "Revision_ds006780" / "results" / "ds006780_summary.json", encoding="utf-8"))
    sf_ks  = np.array([r["k"] for r in sf_sum["ref_stability_nat"]])
    sf_agr = np.array([100.0 * r["agreement"] for r in sf_sum["ref_stability_nat"]])

    # Duration curves from duration_*.json
    dur_sh = json.load(open(ROOT / "Revision_ds006780" / "duration" / "duration_sheffield.json", encoding="utf-8"))["by_length"]
    dur_sr = json.load(open(ROOT / "Revision_ds006780" / "duration" / "duration_srm.json", encoding="utf-8"))["by_length"]
    dur_do = json.load(open(ROOT / "Revision_ds006780" / "duration" / "duration_dortmund.json", encoding="utf-8"))["by_length"]
    dur_sf = json.load(open(ROOT / "Revision_ds006780" / "duration" / "duration_sfari.json", encoding="utf-8"))["by_length"]

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Panel A
    axA.fill_between(ks, nat_lo, nat_hi, color="#1F4E79", alpha=0.20, label="95% band (native)")
    axA.fill_between(ks, car_lo, car_hi, color="#B03A2E", alpha=0.10, label="95% band (CAR)")
    axA.plot(ks, nat_mean, "o-", color="#1F4E79", lw=2.0, ms=5.5, label="mean (native)")
    axA.plot(ks, car_mean, "s--", color="#B03A2E", lw=1.7, ms=5.0, label="mean (common avg. ref.)")
    axA.set_title("A  TD-reference stability vs k", fontweight="bold")
    axA.set_xlabel("number of TD recordings (k)")
    axA.set_ylabel("TD aperiodic exponent")
    axA.set_xticks([5, 10, 15, 20])
    axA.grid(linestyle=":", alpha=0.55)
    axA.legend(loc="upper right", fontsize=8.2)

    # Panel B
    axB.axhline(90.0, color="#777777", linestyle=":", lw=1.1)
    axB.text(3.3, 90.8, "90%", fontsize=8.5, color="#666666")
    axB.plot(ks, nat_agr, "o-", color="#1F4E79", lw=2.0, ms=5.5, label="Sheffield adults (native, N=28)")
    axB.plot(ks, car_agr, "s--", color="#B03A2E", lw=1.7, ms=5.0, label="Sheffield adults (CAR, N=28)")
    axB.plot(sf_ks, sf_agr, "^-.", color="#1E7B47", lw=1.8, ms=5.5, label="SFARI children (native, N=40)")
    axB.set_title("B  Putative E/I class agreement vs k", fontweight="bold")
    axB.set_xlabel("number of TD recordings (k)")
    axB.set_ylabel("agreement with full reference (%)")
    axB.set_ylim(56, 100)
    axB.set_xticks([3, 6, 12, 20, 30])
    axB.grid(linestyle=":", alpha=0.55)
    axB.legend(loc="lower right", fontsize=8.0)

    # Panel C
    def _xy(rows):
        pts = [(r["L"], r["rt_icc"]) for r in rows if "rt_icc" in r and r["rt_icc"] is not None]
        return [p[0] for p in pts], [p[1] for p in pts]

    for rows, lbl, col, mk, ls in [
        (dur_sr, "SRM adults, eyes closed (n=28)",       "#D49B00", "s", "-"),
        (dur_do, "Dortmund adults, eyes closed (n=28)",  "#1E7B47", "^", "-"),
        (dur_sh, "Sheffield adults, eyes closed (n=56)", "#1F4E79", "o", "-"),
        (dur_sf, "SFARI children, eyes open (n=80–101)", "#8E44AD", "D", "--"),
    ]:
        xs, ys_ = _xy(rows)
        axC.plot(xs, ys_, marker=mk, linestyle=ls, color=col, lw=1.9, ms=5.2, label=lbl)
    axC.axhline(0.75, color="#777777", linestyle=":", lw=1.1)
    axC.text(32, 0.762, "ICC = 0.75", fontsize=8.5, color="#666666")
    axC.axvline(120, color="#1F4E79", linestyle="--", alpha=0.28, lw=1.2)
    axC.set_title("C  Within-recording stability vs duration", fontweight="bold")
    axC.set_xlabel("non-overlapping window length (s)")
    axC.set_ylabel("test–retest ICC(A,1) of exponent")
    axC.set_xticks([30, 60, 90, 120, 180])
    axC.set_ylim(0.42, 1.00)
    axC.grid(linestyle=":", alpha=0.55)
    axC.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    save_both(fig, "Figure2")


def make_figure3():
    """Figure 3: (A) Full individual aperiodic exponent distributions + within-subject Margin-A error bars
    for ASD and all three adult TD pools + model TD line; (B) Cross-reference agreement (%) on putative E/I."""
    F_sh = pickle.load(open(ROOT / "Revision_ds006780" / "duration" / "feat_sheffield.pkl", "rb"))
    F_do = pickle.load(open(ROOT / "Revision_ds006780" / "duration" / "feat_dortmund.pkl", "rb"))
    F_sr = pickle.load(open(ROOT / "Revision_ds006780" / "duration" / "feat_srm.pkl", "rb"))

    pools = [
        ("ASD\n(ORDA, n=28)",      [r for r in F_sh if r["group"] == "ASD"], "#5C677D"),
        ("ORDA TD\n(same cohort)", [r for r in F_sh if r["group"] == "TD"],  "#137A7F"),
        ("Dortmund TD\n(ds005385)", F_do,                                    "#1E7B47"),
        ("SRM TD\n(ds003775)",      F_sr,                                    "#D49B00"),
    ]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    rng = np.random.default_rng(42)

    for idx, (lbl, items, col) in enumerate(pools):
        exps = np.array([r["W"]["A120"][1] for r in items])
        mAs  = np.array([r["W"]["A120"][3] for r in items])
        parts = axA.violinplot([exps], positions=[idx], widths=0.55, showmeans=False, showextrema=False, showmedians=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(col); pc.set_edgecolor(col); pc.set_alpha(0.22)
        jit = rng.uniform(-0.11, 0.11, size=len(exps))
        axA.errorbar(idx + jit, exps, yerr=mAs, fmt="o", ms=4.6, color=col, ecolor=col,
                     elinewidth=0.9, capsize=1.8, alpha=0.78, zorder=3)
        m_val = float(exps.mean())
        axA.hlines(m_val, idx - 0.24, idx + 0.24, colors=col, lw=2.6, zorder=4)
        top_y = float(np.max(exps + mAs)) + 0.07
        axA.text(idx, top_y, f"mean {m_val:.3f}\n(SD {exps.std(ddof=1):.2f})",
                 ha="center", va="bottom", fontsize=8.3, color=col, fontweight="bold")

    # Model TD reference line
    axA.axhline(-0.280, color="#B03A2E", lw=2.2, linestyle="-", zorder=2)
    axA.text(-0.42, -0.21, "Model TD (simulated, white-noise drive) = −0.280", color="#B03A2E",
             fontsize=9.0, fontweight="bold")
    axA.scatter([], [], color="#5C677D", s=28, label="individual recording ± within-subject SD (Margin A)")
    axA.plot([], [], color="#333333", lw=2.6, label="pool mean exponent")

    axA.set_xticks(range(len(pools)))
    axA.set_xticklabels([p[0] for p in pools], fontsize=9.2)
    axA.set_ylabel("aperiodic (1/f) exponent")
    axA.set_ylim(-0.48, 2.82)
    axA.set_xlim(-0.55, 3.55)
    axA.grid(axis="y", linestyle=":", alpha=0.55)
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)
    axA.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.4)
    axA.set_title("A  Individual exponent distributions vs TD references", fontweight="bold", loc="left")

    # Panel B
    pairs = ["Dortmund\nvs ORDA", "SRM\nvs Dortmund", "SRM\nvs ORDA"]
    vals  = [96.4, 57.1, 53.6]
    disp  = ["96%", "57%", "54%"]
    cols  = ["#1E7B47", "#D49B00", "#B03A2E"]
    y_pos = np.arange(len(pairs))
    axB.barh(y_pos, vals, height=0.55, color=cols)
    for y, v, tx in zip(y_pos, vals, disp):
        axB.text(v + 2.0, y, tx, va="center", ha="left", fontweight="bold", fontsize=10)
    axB.set_yticks(y_pos)
    axB.set_yticklabels(pairs, fontsize=9.8)
    axB.set_xlim(0, 112)
    axB.set_xlabel("putative E/I classification agreement (%)")
    axB.grid(axis="x", linestyle=":", alpha=0.55)
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
    axB.set_title("B  Agreement between TD references", fontweight="bold", loc="left")

    fig.tight_layout()
    save_both(fig, "Figure3")


if __name__ == "__main__":
    make_figure1()
    make_figure2()
    make_figure3()
    # Copy graphical abstract into Enviar_Revisado as well
    ga = ROOT / "Enviar" / "graphycal_abstract.tiff"
    if ga.exists():
        shutil.copy2(ga, ENV_REV / "graphycal_abstract.tiff")
    print("[done] All 3 revised figures generated!", flush=True)
