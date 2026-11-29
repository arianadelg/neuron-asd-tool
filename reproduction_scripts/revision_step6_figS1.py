"""Generate 300-dpi Supplementary Figure S1 (Panel A: +/-20% structural parameter robustness;
Panel B: 6-condition ASD/TD parameter-triple sensitivity from Table S9)."""
import json
import sys
from pathlib import Path
import numpy as np
import scipy.signal as signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\arian\Desktop\ARTICULOS_REVISION\NEURON\NeuroInformatics")
sys.path.insert(0, str(ROOT / "neuron-asd-repo" / "neuron-asd-repo"))

from neuron_asd import engine
from neuron_asd.explorer_core import enable_fast_engine

enable_fast_engine(engine)

STEP3_JSON = ROOT / "Revision_ds006780" / "revision_final" / "step3_summary.json"
OUT_DIR = ROOT / "Enviar_Revisado"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR2 = ROOT / "Revision_ds006780" / "revision_final" / "figures"
OUT_DIR2.mkdir(parents=True, exist_ok=True)


def mean_psd_db(params, n_seeds=8, dur_s=20.0, fs=200):
    psds = []
    nm = engine.NeuralMass(**params, fs=fs)
    for s in range(n_seeds):
        sig = nm.simulate_single(duration_sec=dur_s, seed=100 + s)
        freqs, pxx = signal.welch(sig, fs=fs, nperseg=512, noverlap=256)
        psds.append(10.0 * np.log10(np.maximum(pxx, 1e-18)))
    return freqs, np.mean(psds, axis=0)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
    })

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(11.2, 4.5), gridspec_kw={"width_ratios": [1.08, 1.12]}
    )

    # --- Panel A: +/-20% variation of structural parameters (tau_e, w_ee, w_ei1) ---
    asd_base = dict(engine.ASD_PARAMS)
    td_base = dict(engine.TD_PARAMS)

    freqs, psd_asd0 = mean_psd_db(asd_base)
    _, psd_td0 = mean_psd_db(td_base)

    asd_env = [psd_asd0]
    td_env = [psd_td0]
    # Vary tau_e, w_ee, w_ei1 (via g_nmda_ei multiplier) by +/-20%
    for knob, base_val in [("tau_e", 0.005), ("w_ee", 15.0), ("w_ei1", 1.0)]:
        for mult in (0.80, 1.20):
            pa = dict(asd_base)
            pt = dict(td_base)
            if knob == "w_ei1":
                pa["g_nmda_ei"] = pa["g_nmda_ei"] * mult
                pt["g_nmda_ei"] = pt["g_nmda_ei"] * mult
            else:
                pa[knob] = base_val * mult
                pt[knob] = base_val * mult
            _, pa_psd = mean_psd_db(pa)
            _, pt_psd = mean_psd_db(pt)
            asd_env.append(pa_psd)
            td_env.append(pt_psd)

    asd_min = np.min(asd_env, axis=0)
    asd_max = np.max(asd_env, axis=0)
    td_min = np.min(td_env, axis=0)
    td_max = np.max(td_env, axis=0)

    mask = (freqs >= 1.0) & (freqs <= 75.0)
    f_plot = freqs[mask]

    axA.fill_between(f_plot, asd_min[mask], asd_max[mask], color="#d95f02", alpha=0.22,
                     label="ASD endpoint ±20% envelope (τE, wEE, wEI1)")
    axA.plot(f_plot, psd_asd0[mask], color="#d95f02", lw=2.0, label="ASD nominal (0.60, 0.80, 0.15)")

    axA.fill_between(f_plot, td_min[mask], td_max[mask], color="#1b9e77", alpha=0.22,
                     label="TD endpoint ±20% envelope (τE, wEE, wEI1)")
    axA.plot(f_plot, psd_td0[mask], color="#1b9e77", lw=2.0, ls="--", label="TD nominal (1.00, 1.00, 0.00)")

    for b_lo, b_hi, b_lbl in [(0.5, 4, "δ"), (4, 8, "θ"), (8, 13, "α"), (13, 30, "β"), (30, 75, "γ")]:
        if b_lo >= 1.0:
            axA.axvline(b_lo, color="#bbbbbb", lw=0.7, ls=":")
        xm = 0.5 * (max(b_lo, 1.0) + min(b_hi, 75.0))
        axA.text(xm, axA.get_ylim()[1] if False else 2.5, b_lbl, ha="center", va="bottom",
                 fontsize=8.5, color="#555555")

    ylim_lo = min(asd_min[mask].min(), td_min[mask].min()) - 2.5
    ylim_hi = max(asd_max[mask].max(), td_max[mask].max()) + 4.5
    axA.set_ylim(ylim_lo, ylim_hi)
    # Reposition band labels near top
    for txt in list(axA.texts):
        txt.set_y(ylim_hi - 2.2)

    axA.set_xlim(1.0, 75.0)
    axA.set_xlabel("Frequency (Hz)")
    axA.set_ylabel("Simulated power spectral density (dB)")
    axA.set_title("A. Structural parameter robustness (±20%)", fontweight="bold", loc="left")
    axA.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.grid(axis="y", alpha=0.25, ls="--")

    # --- Panel B: 6-condition ASD/TD parameter-triple sensitivity (C3 / Table S9) ---
    with open(STEP3_JSON, "r", encoding="utf-8") as f:
        s3 = json.load(f)["c3_parameter_triple_sensitivity"]

    cond_order = [
        ("nominal", "Nominal\n(0.60, 0.80, 0.15)"),
        ("no_slow_drive", "No slow drive\n(A_lf = 0)"),
        ("compressed_50pct", "Half contrast\n(0.80, 0.90, 0.075)"),
        ("shifted_plus15", "Shifted +15%\n(0.69, 0.92 → 1.15)"),
        ("reversed_axis", "Reversed polarity\n(1.00 → 0.60)"),
        ("opposite_premise", "Excess inhibition\n(E→I1 = 1.25)"),
    ]

    y = np.arange(len(cond_order))[::-1]
    eff_pct = [100.0 * s3[k]["n_effective_single"] / 28.0 for k, _ in cond_order]
    lead_pct = [100.0 * s3[k]["same_leading_vs_nominal"] for k, _ in cond_order]
    top5_pct = [100.0 * s3[k]["nominal_lead_in_cond_top5"] for k, _ in cond_order]
    ent_vals = [s3[k]["entropy"] for k, _ in cond_order]

    h = 0.25
    axB.barh(y + h, eff_pct, height=h, color="#4daf4a", alpha=0.85, label="Effective single modulation (% of 28)")
    axB.barh(y, top5_pct, height=h, color="#377eb8", alpha=0.85, label="Nominal rank-1 retained in top-5 (%)")
    axB.barh(y - h, lead_pct, height=h, color="#e41a1c", alpha=0.85, label="Exact same rank-1 vs nominal (%)")

    for yi, ep, tp, lp, ent in zip(y, eff_pct, top5_pct, lead_pct, ent_vals):
        axB.text(max(ep, tp, lp) + 1.8, yi, f"H={ent:.2f}", va="center", ha="left", fontsize=8.0, color="#333333")

    axB.set_yticks(y)
    axB.set_yticklabels([lbl for _, lbl in cond_order])
    axB.set_ylim(-1.65, len(cond_order) - 0.42)
    axB.set_xlim(0, 118)
    axB.set_xlabel("Percentage across cohort (%)   [H = normalized entropy]")
    axB.set_title("B. Sensitivity to ASD/TD parameter triple (n = 28)", fontweight="bold", loc="left")
    axB.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.grid(axis="x", alpha=0.25, ls="--")

    fig.tight_layout(pad=1.4)
    for out_d in (OUT_DIR, OUT_DIR2):
        fig.savefig(out_d / "FigureS1.png", dpi=300)
        fig.savefig(out_d / "FigureS1.jpg", dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved FigureS1.png and FigureS1.jpg successfully.")


if __name__ == "__main__":
    main()
