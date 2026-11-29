r"""
Neuron ASD — headless manuscript table generator (Tables 1, 2, S7)
==================================================================

Reproduces the per-subject recommendation tables using the unified v1.0 pipeline:
  * harmonized common central ROI (channels of CENTRAL_ROI present in >=85% of all recordings,
    giving the 11-channel ROI on Sheffield/ORDA),
  * TD-centred putative E/I axis calibration (TD mean +/- 2 SD -> [0.6, 1.0], flatter -> 0.6,
    with Margin A converted to axis units),
  * numba fast engine (self-tested vs the reference NumPy engine to <1e-9 dB),
  * measured unified response-noise floor (~0.145 dB),
  * greedy multi-target combinations (>=2 targets) corrected by `combo_ai_general.keras` via
    pure-NumPy ComboNet (no TensorFlow installation required).

Outputs (in OUT_DIR):
  table1_leading_single.csv   — Table 1 (best single modulation per subject)
  table2_combination.csv      — Table 2 (optimal >=2-target combination per subject, with reduction %)
  tableS7_top5.csv            — Supplementary Table S7 (top-5 single-modulation shortlist per subject)
  tables_manuscript.md        — Markdown pipe-tables ready to paste
"""
import os, sys, glob, csv, time, warnings
import numpy as np

# ============================== CONFIG — EDIT THESE ==============================
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASD_DIR   = r"C:\Users\arian\Desktop\NEURON\paper_Neuron\EEG\ASD"
TD_DIR    = r"C:\Users\arian\Desktop\NEURON\paper_Neuron\EEG\TD_ORDA"
OUT_DIR   = r"C:\Users\arian\Desktop\NEURON\tables_v1"
COMBO_AI  = r"combo_ai_general.keras"

N_TERRAINS = 40
SEEDS_N    = 4
N_RUNS     = 8
GREEDY_K   = 4
FLOOR_MULT = 1.0
# ================================================================================

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
for cand_root in (REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if cand_root not in sys.path:
        sys.path.insert(0, cand_root)
os.makedirs(OUT_DIR, exist_ok=True)

import neuron_asd.engine as N
from neuron_asd import app
import neuron_asd.explorer_core as EC

BANDS = list(N.BANDS.keys()); FS = N.FS
EC.enable_fast_engine(N)
net, net_path = EC.load_combo_net(COMBO_AI if os.path.exists(COMBO_AI) else None)
nonlinear_fn = EC.make_nonlinear_fn(N, net)
print(f"Combination AI: {'loaded (' + str(net_path) + ')' if net else 'not found (additive fallback)'}")


def main():
    asd_files = app._gather_files(ASD_DIR)
    td_files  = app._gather_files(TD_DIR)
    roi, _ = app._common_roi(asd_files + td_files)
    if len(roi) < app.MIN_ROI_CHANNELS:
        roi = list(app.HARMONIZED_ROI_11)
    print(f"Harmonized ROI ({len(roi)} ch): {roi}")

    ref = app.build_reference(td_files, roi=roi)
    app.reference_summary(ref)

    SEEDS = list(N.RESP_SEEDS[:SEEDS_N])
    SIGMA_B, RAW_FLOOR = EC.measure_floor(N, EC.terrain_at, SEEDS, N_RUNS)
    print(f"Measured noise floor = {RAW_FLOOR:.3f} dB")

    ASD = {}
    for fp in asd_files:
        nm = os.path.splitext(os.path.basename(fp))[0]
        raw = app._load_raw(fp)
        sig, _ = app._roi_signal(raw, roi)
        if sig is not None:
            ASD[nm] = app._features_and_sd(sig)

    def _sort_key(s):
        digits = "".join(ch for ch in s if ch.isdigit())
        return (len(s), int(digits) if digits else 0, s)

    subj = sorted(ASD, key=_sort_key)
    Z = np.zeros(len(N.MOD_ORDER)); moves_all = N._modulation_moves()
    rows_t1, rows_t2, rows_s7 = [], [], []
    t0 = time.time()
    for nm in subj:
        b, e, _, sd = ASD[nm]
        ei_c, hw = EC.place_td_centred(e, sd, ref.exponent, ref.exponent_sd)
        lo, hi = max(0.6, ei_c - hw), min(1.0, ei_c + hw)
        if hi - lo < 1e-6:
            hi = min(1.0, lo + 0.02)
        ens = []
        for ei_pt in np.linspace(lo, hi, N_TERRAINS):
            bl = EC.terrain_at(float(ei_pt))
            for s in SEEDS:
                base = N._bands_vec(bl, Z, s, N_RUNS)
                ens.append({(tn, dr): N._bands_vec(bl, vec, s, N_RUNS) - base for (tn, dr, sg, vec) in moves_all})
        res = EC.recommend(N, b, ref.bands, ens, sigma_b=SIGMA_B, raw_floor=RAW_FLOOR,
                           floor_mult=FLOOR_MULT, conf_min=0.0, band_sigma=2.0, greedy_k=GREEDY_K,
                           ei_center=ei_c, nonlinear_fn=nonlinear_fn)
        d0 = res["d0"]; singles = res["singles"]; mv, cg, cc = res["combo"]
        if singles:
            t, d, g, c = singles[0]
            rows_t1.append((nm, f"{t} {d}", f"{g:.2f}", f"{c:.2f}"))
            for rk, (t, d, g, c) in enumerate(singles[:5], 1):
                rows_s7.append((nm if rk == 1 else "", str(rk), f"{t} {d}", f"{g:.2f}", f"{c:.2f}"))
        else:
            rows_t1.append((nm, "No effective single modulation", "—", "—"))
            rows_s7.append((nm, "—", "no effective single modulation", "—", "—"))
        if len(mv) >= 2:
            red = 100.0 * cg / d0 if d0 > 1e-9 else 0.0
            rows_t2.append((nm, " + ".join(f"{a} {b}" for a, b in mv), f"{cg:.2f}", f"{cc:.2f}", f"{red:.0f}%"))
        else:
            rows_t2.append((nm, "No effective combination", "—", "—", "—"))

    def write_csv(path, header, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    write_csv(os.path.join(OUT_DIR, "table1_leading_single.csv"),
              ["Subject", "Leading single modulation", "Gain (dB)", "Confidence"], rows_t1)
    write_csv(os.path.join(OUT_DIR, "table2_combination.csv"),
              ["Subject", "Optimal combination", "Total gain (dB)", "Confidence", "Reduction"], rows_t2)
    write_csv(os.path.join(OUT_DIR, "tableS7_top5.csv"),
              ["Subject", "Rank", "Modulation (target - direction)", "Gain (dB)", "Confidence"], rows_s7)
    print(f"Done in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
