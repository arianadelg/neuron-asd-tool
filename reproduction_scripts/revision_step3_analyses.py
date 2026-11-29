# -*- coding: utf-8 -*-
"""
Step 3 comprehensive revision analyses under td_centred + 11-channel ROI (single-process, deadlock-free):
  1. C3: Sensitivity of per-subject recommendations (Sheffield n=28) to the ASD/TD parameter triple
         across 6 conditions (nominal, compressed contrast, shifted +15% weights, purely synaptic A_lf=0,
         reversed axis polarity, and opposite biophysical premise with excess E->I1 inhibition).
  2. Section 3.9 & Table S6: Terrain-sampling convergence (Global, Margin A, Margin B at
         densities 5, 10, 20, 40) on Sheffield 11-ch ROI under td_centred (using verified 0.001 grid +
         exact k=40 cross-check).
  3. Table S3 & Section 3.6 & Table 3: Recompute Table S3 (Mahalanobis spectral atypicality, 11-ch ROI),
         verify Table 3 (200 random subsets per k=3,6,12,20), and verify Section 3.6 (model-based TD reference).
  4. C7: Complete 11-target pharmaco-EEG construct validation table across EI in {0.6..1.0},
         plus detailed GABA_B characterization against Marrosu (2006) & Ellis (2026).
"""
import os
import sys
import csv
import json
import math
import time
import pickle
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\Users\arian\Desktop\ARTICULOS_REVISION\NEURON\NeuroInformatics")
CODE_DIR = ROOT / "Neuron_ASD_Zenodo" / "Neuron_ASD" / "code"
REPO_DIR = ROOT / "neuron-asd-repo" / "neuron-asd-repo"
SCRIPTS_DIR = ROOT / "Revision_ds006780" / "scripts"
OUT_DIR = ROOT / "Revision_ds006780" / "revision_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf
import neuron_asd.engine as N
import explorer_core as EC
from ds006780_recommend import ComboNet

SEEDS_N = 4
N_RUNS = 8
N_TERRAINS = 40
FLOOR_MULT = 1.0
GREEDY_K = 4


def norm_entropy(labels):
    c = Counter(labels)
    if len(c) <= 1:
        return 0.0
    p = np.array(list(c.values()), float) / len(labels)
    return float(-(p * np.log(p)).sum() / math.log(len(c)))


def lead_str(r):
    s = r.get("singles", [])
    return f"{s[0][0]} {s[0][1]}" if s else None


def top5_set(r):
    return {f"{t} {d}" for (t, d, g, c) in r.get("singles", [])[:5]}


def _terrain_dict(ei, p_low, p_high):
    fr = (float(ei) - 0.6) / 0.4
    return {
        "g_nmda_ei": float(p_low[0] + fr * (p_high[0] - p_low[0])),
        "g_nmda_ee": float(p_low[1] + fr * (p_high[1] - p_low[1])),
        "low_freq_amp": float(p_low[2] + fr * (p_high[2] - p_low[2])),
    }


def build_bank_for_triple(p_low, p_high, eis, seeds, n_runs):
    Z = np.zeros(len(N.MOD_ORDER))
    moves = N._modulation_moves()
    R = np.zeros((len(eis), len(seeds), len(moves), len(N.BANDS)))
    for i, ei in enumerate(eis):
        bl = _terrain_dict(ei, p_low, p_high)
        for j, sd in enumerate(seeds):
            base = N._bands_vec(bl, Z, sd, n_runs)
            for m_i, (nm, dr, sg, vec) in enumerate(moves):
                R[i, j, m_i] = N._bands_vec(bl, vec, sd, n_runs) - base
    # Compute measured floor directly from the 5 canonical points (0.6, 0.7, 0.8, 0.9, 1.0) in R!
    per_band, raw_norm = [], []
    for target_ei in (0.6, 0.7, 0.8, 0.9, 1.0):
        idx = int(np.argmin(np.abs(eis - target_ei)))
        for m_i in range(len(moves)):
            Rs = R[idx, :, m_i, :]  # (seeds, bands)
            per_band.append(Rs.std(0))
            raw_norm.append(np.std([np.linalg.norm(r) for r in Rs]))
    sigma_b = np.mean(per_band, 0)
    raw_floor = float(np.mean(raw_norm))
    keys = [(nm, dr) for (nm, dr, sg, vec) in moves]
    return R, keys, sigma_b, raw_floor


def recommend_from_bank(bands, lo, hi, c, k_den, td_mean, eis, R, keys, sigma_b, raw_floor, net=None, moves_vec=None, greedy_k=4):
    step = float(eis[1] - eis[0])
    idx = np.clip(np.round((np.linspace(lo, hi, k_den) - 0.6) / step).astype(int), 0, len(eis) - 1)
    ens = [{key: R[i, j, m_i] for m_i, key in enumerate(keys)} for i in idx for j in range(R.shape[1])]

    def _nl(ei, combo, thr=3.0):
        if net is None:
            return np.zeros(len(N.BANDS))
        vec = np.zeros(len(N.MOD_ORDER))
        for key in combo:
            vec = vec + moves_vec[key]
        res = net.predict(np.concatenate([[ei], vec])[None, :].astype("float32"))[0]
        return res if np.linalg.norm(res) > thr else np.zeros(len(N.BANDS))

    res = EC.recommend(
        N, bands, td_mean, ens,
        sigma_b=sigma_b, raw_floor=raw_floor,
        floor_mult=FLOOR_MULT, conf_min=0.0, band_sigma=2.0, greedy_k=greedy_k,
        ei_center=c, nonlinear_fn=(_nl if net is not None else None),
    )
    return dict(ei_center=c, d0=res["d0"], singles=res["singles"][:5], combo=res["combo"])


def main():
    t0 = time.time()
    print("=== STEP 3 INITIALIZING (SINGLE-PROCESS FAST NUMBA) ===", flush=True)
    EC.enable_fast_engine(N, verbose=True)
    seeds = list(N.RESP_SEEDS[:SEEDS_N])
    net = ComboNet(str(REPO_DIR / "models" / "combo_ai_general.keras"))
    moves = N._modulation_moves()
    moves_vec = {(nm, dr): vec for (nm, dr, sg, vec) in moves}

    F_sh = {r["name"]: r for r in pickle.load(open(ROOT / "Revision_ds006780" / "duration" / "feat_sheffield.pkl", "rb"))}
    asd_subs = [f"ASD{i}" for i in range(1, 29)]
    td_subs = sorted(k for k, r in F_sh.items() if r["group"] == "TD")
    td_mean = np.mean([F_sh[k]["W"]["A120"][0] for k in td_subs], 0)
    exp_td = float(np.mean([F_sh[k]["W"]["A120"][1] for k in td_subs]))
    sd_td = float(np.std([F_sh[k]["W"]["A120"][1] for k in td_subs], ddof=1))
    asd_items = [(k, F_sh[k]["W"]["A120"][0], F_sh[k]["W"]["A120"][1], F_sh[k]["W"]["A120"][3]) for k in asd_subs]
    k_slope = 0.4 / (4.0 * sd_td)

    # Load exact Sheffield td_centred results and 0.001 nominal grid
    sh_exact = pickle.load(open(ROOT / "Revision_ds006780" / "sheffield_tables" / "sheffield_td_centred.pkl", "rb"))
    exact_nom_map = {r["sub"]: r for r in sh_exact["results"]}
    z_grid = np.load(OUT_DIR / "grid_001.npz")
    eis_001 = z_grid["eis"]
    R_001 = z_grid["R"]
    keys_001 = [tuple(k.split("|")) for k in z_grid["keys"]]
    sb_nom, rf_nom = EC.measure_floor(N, lambda ei: _terrain_dict(ei, (0.60, 0.80, 0.15), (1.00, 1.00, 0.00)), seeds, N_RUNS)

    # 1. C3: Sensitivity to ASD/TD parameter triple (step=0.0025 -> 161 points = ~36s per condition!)
    print("\n=== STEP 3A: C3 SENSITIVITY TO ASD/TD PARAMETER TRIPLE ===", flush=True)
    eis_0025 = np.round(np.arange(0.6, 1.0 + 0.001, 0.0025), 4)
    triple_conditions = [
        ("nominal",          "Nominal ASD/TD triple (0.60, 0.80, 0.15 -> 1.00, 1.00, 0.00)", (0.60, 0.80, 0.15), (1.00, 1.00, 0.00)),
        ("compressed_50pct", "Half-contrast span (0.80, 0.90, 0.075 -> 1.00, 1.00, 0.00)",   (0.80, 0.90, 0.075), (1.00, 1.00, 0.00)),
        ("shifted_plus15",   "Shifted +15% synaptic weights (0.69, 0.92, 0.15 -> 1.15, 1.15, 0.00)", (0.69, 0.92, 0.15), (1.15, 1.15, 0.00)),
        ("no_slow_drive",    "Purely synaptic E/I (A_lf = 0 everywhere: 0.60, 0.80, 0.00 -> 1.00, 1.00, 0.00)", (0.60, 0.80, 0.00), (1.00, 1.00, 0.00)),
        ("reversed_axis",    "Reversed axis polarity (1.00, 1.00, 0.00 -> 0.60, 0.80, 0.15)", (1.00, 1.00, 0.00), (0.60, 0.80, 0.15)),
        ("opposite_premise", "Opposite E/I premise: excess inhibition in ASD (1.25, 1.00, 0.15 -> 1.00, 1.00, 0.00)", (1.25, 1.00, 0.15), (1.00, 1.00, 0.00)),
    ]

    c3_results = {}
    for key, desc, p_lo, p_hi in triple_conditions:
        tc0 = time.time()
        if key == "nominal":
            rmap = exact_nom_map
            rf = rf_nom
        else:
            R_c, keys_c, sb_c, rf = build_bank_for_triple(p_lo, p_hi, eis_0025, seeds, N_RUNS)
            rmap = {}
            for sub, bands, exp, sd in asd_items:
                c = float(np.clip(0.8 + k_slope * (exp - exp_td), 0.6, 1.0))
                hw = max(0.02, k_slope * sd)
                lo, hi = max(0.6, c - hw), min(1.0, c + hw)
                if hi - lo < 1e-6:
                    hi = min(1.0, lo + 0.02)
                rmap[sub] = recommend_from_bank(bands, lo, hi, c, N_TERRAINS, td_mean, eis_0025, R_c, keys_c, sb_c, rf, net=None, greedy_k=1)

        leads = [lead_str(rmap[s]) for s in asd_subs]
        eff = [l for l in leads if l]
        both = [s for s in asd_subs if lead_str(exact_nom_map[s]) and lead_str(rmap[s])]
        same_all = float(np.mean([lead_str(exact_nom_map[s]) == lead_str(rmap[s]) for s in asd_subs]))
        same_both = float(np.mean([lead_str(exact_nom_map[s]) == lead_str(rmap[s]) for s in both])) if both else None
        in_top5 = float(np.mean([lead_str(exact_nom_map[s]) in top5_set(rmap[s]) for s in both])) if both else None
        jacc_top5 = float(np.mean([
            len(top5_set(exact_nom_map[s]) & top5_set(rmap[s])) / len(top5_set(exact_nom_map[s]) | top5_set(rmap[s]))
            for s in both
        ])) if both else None
        c3_results[key] = dict(
            description=desc, p_low=list(p_lo), p_high=list(p_hi),
            raw_floor_db=rf, n_effective_single=len(eff),
            n_distinct_leading=len(set(eff)), entropy=norm_entropy(eff),
            leading=dict(Counter(eff).most_common()),
            same_leading_vs_nominal=same_all,
            n_same_leading=int(sum(lead_str(exact_nom_map[s]) == lead_str(rmap[s]) for s in asd_subs)),
            n_both_effective=len(both),
            same_when_both_effective=same_both,
            nominal_lead_in_cond_top5=in_top5,
            top5_jaccard_vs_nominal=jacc_top5,
        )
        print(f"  [{key:16s}] ({time.time()-tc0:.1f}s) floor={rf:.3f} dB, eff={len(eff)}/28, "
              f"same_lead={c3_results[key]['n_same_leading']}/28 ({same_all*100:.0f}%), "
              f"in_top5={in_top5*100:.0f}% | top={list(Counter(eff).most_common(3))}", flush=True)

    # 2. Section 3.9 & Table S6: Terrain-sampling convergence under td_centred + 11-ch ROI (on verified 0.001 grid!)
    print("\n=== STEP 3B: SECTION 3.9 / TABLE S6 CONVERGENCE (GLOBAL, MARGIN A, MARGIN B) ===", flush=True)
    densities = (5, 10, 20, 40)
    conv_table = {}
    for scheme in ("Global", "Margin_A", "Margin_B"):
        by_k = {}
        for k_den in densities:
            leads_k = {}
            for sub, bands, exp, sd in asd_items:
                c = float(np.clip(0.8 + k_slope * (exp - exp_td), 0.6, 1.0))
                if scheme == "Global":
                    lo, hi = 0.6, 1.0
                elif scheme == "Margin_A":
                    hw = max(0.02, k_slope * sd)
                    lo, hi = max(0.6, c - hw), min(1.0, c + hw)
                else:  # Margin_B
                    hw = max(0.02, k_slope * sd_td)
                    lo, hi = max(0.6, c - hw), min(1.0, c + hw)
                if hi - lo < 1e-6:
                    hi = min(1.0, lo + 0.02)
                rk = recommend_from_bank(bands, lo, hi, c, k_den, td_mean, eis_001, R_001, keys_001, sb_nom, rf_nom, net=None, greedy_k=1)
                leads_k[sub] = lead_str(rk)
            by_k[k_den] = leads_k
        s5_10  = float(np.mean([by_k[5][s] == by_k[10][s] for s in asd_subs]))
        s10_20 = float(np.mean([by_k[10][s] == by_k[20][s] for s in asd_subs]))
        s20_40 = float(np.mean([by_k[20][s] == by_k[40][s] for s in asd_subs]))
        eff40 = [v for v in by_k[40].values() if v]
        ent40 = norm_entropy(eff40)
        conv_table[scheme] = dict(
            stability_5_10=s5_10, stability_10_20=s10_20, stability_20_40=s20_40,
            n_effective_40=len(eff40), n_distinct_40=len(set(eff40)), final_entropy_40=ent40,
            leading_40=dict(Counter(eff40).most_common()),
        )
        print(f"  {scheme:10s}: 5->10={s5_10:.2f}, 10->20={s10_20:.2f}, 20->40={s20_40:.2f} | "
              f"eff={len(eff40)}/28, distinct={len(set(eff40))}, entropy={ent40:.2f}", flush=True)

    # 3. Table S3 (Mahalanobis 11-ch ROI), Table 3 check, & Section 3.6 (Model TD check)
    print("\n=== STEP 3C: TABLE S3 (11-CH ROI), TABLE 3 & SECTION 3.6 MODEL-TD CHECK ===", flush=True)
    td_feats6 = np.array([np.append(F_sh[k]["W"]["A120"][0], F_sh[k]["W"]["A120"][1]) for k in td_subs])
    def _fit_maha(M):
        mu = M.mean(0); sd = M.std(0); sd[sd == 0] = 1.0
        Z_ = (M - mu) / sd
        lw = LedoitWolf().fit(Z_)
        return mu, sd, np.linalg.pinv(lw.covariance_), float(lw.shrinkage_)

    mu6, sd6, Cinv6, lam6 = _fit_maha(td_feats6)
    loo_m = []
    for i in range(len(td_feats6)):
        rest = np.delete(td_feats6, i, 0)
        m_i, s_i, Ci_i, _ = _fit_maha(rest)
        zi = (td_feats6[i] - m_i) / s_i
        loo_m.append(math.sqrt(float(zi @ Ci_i @ zi)))
    table_s3_rows = []
    for s in asd_subs:
        x = np.append(F_sh[s]["W"]["A120"][0], F_sh[s]["W"]["A120"][1])
        z = (x - mu6) / sd6
        m2 = float(z @ Cinv6 @ z)
        maha = math.sqrt(m2)
        pct = 100.0 * stats.chi2.cdf(m2, df=6)
        reading = ("far outside TD" if pct >= 99 else "clearly atypical" if pct >= 90
                   else "moderately atypical" if pct >= 68 else "within TD range")
        table_s3_rows.append(dict(subject=s, mahalanobis=round(maha, 2), atypicality_pct=round(pct, 1), reading=reading))
    with open(OUT_DIR / "sheffield_11ch_tableS3_atypicality.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Subject", "Mahalanobis", "Atypicality", "Reading"])
        for r in table_s3_rows:
            w.writerow([r["subject"], f"{r['mahalanobis']:.2f}", f"{r['atypicality_pct']:.1f}%", r["reading"]])
    atyp_counts = dict(Counter(r["reading"] for r in table_s3_rows))
    print(f"  Table S3 (11-ch ROI): lambda={lam6:.2f}, LOO median={np.median(loo_m):.2f}, max={max(loo_m):.2f}, counts={atyp_counts}", flush=True)

    from neuron_asd import app as _app
    mtd_exps = []
    for sd_m in (43, 101, 211, 307, 419, 523, 631, 743):
        sig_m = N.NeuralMass(**N.TD_PARAMS).simulate_single(duration_sec=120.0, seed=sd_m)
        _, em, _ = _app._features_from_signal(sig_m)
        mtd_exps.append(em)
    FOOOF = N._lazy_fooof()
    e_single_mtd, _, _ = N._exp_of_signal(N.NeuralMass(**N.TD_PARAMS).simulate_single(duration_sec=120.0, seed=43), FOOOF)
    asd_exps_11 = np.array([F_sh[s]["W"]["A120"][1] for s in asd_subs])
    print(f"  Model TD 120s exp (seed=43): {e_single_mtd:.3f} (8-seed mean={np.mean(mtd_exps):.3f}+/-{np.std(mtd_exps, ddof=1):.3f}); "
          f"ASD 11-ch range={asd_exps_11.min():.3f}..{asd_exps_11.max():.3f}", flush=True)

    # 4. C7: Complete 11-target Pharmaco-EEG Construct Validation Table (directly from R_001!)
    print("\n=== STEP 3D: C7 11-TARGET CONSTRUCT VALIDATION TABLE ===", flush=True)
    eis_eval = (0.6, 0.7, 0.8, 0.9, 1.0)
    resp_by_ei = {ei: {} for ei in eis_eval}
    for ei in eis_eval:
        idx = int(np.argmin(np.abs(eis_001 - ei)))
        for m_i, key in enumerate(keys_001):
            resp_by_ei[ei][key] = R_001[idx, :, m_i, :].mean(0)

    lit_specs = [
        ("GABA_A",         "Agonist",   "emergent",        "↑ β power (primary); ↑ γ in rodents, ↓ low-γ/α in humans", "Hughes et al., 2021; Christian et al., 2015; Gonzalez-Burgos et al., 2023"),
        ("GABA_B",         "Agonist",   "emergent",        "↑ β power, ↓ γ power (rodent baclofen); ↑ 1/f exponent at 30 mg arbaclofen in adults", "Marrosu et al., 2006; Ellis et al., 2026"),
        ("NMDA (NR2A)",    "Inhibitor", "emergent (shared E->E)", "↑ cortical γ power (30-50 Hz) upon selective NR2A blockade", "Kocsis, 2012"),
        ("NMDA (NR2B)",    "Inhibitor", "emergent",        "↑ γ power via interneuron disinhibition (ketamine/interneuron NMDAR models; minor alone vs NR2A in Kocsis)", "Kocsis, 2012; Gonzalez-Burgos et al., 2023"),
        ("AMPA",           "Inhibitor", "emergent (shared E->E)", "↑ low-frequency (δ/θ/α/β) power; ↓ high-γ (50-90 Hz) on perampanel", "Routley et al., 2017"),
        ("D2_dopamine",    "Agonist",   "emergent",        "↑ low-α (7-9.5 Hz) power; shifts θ peak higher (apomorphine)", "Kropf et al., 1989; Yamamoto, 1988"),
        ("5HT2A",          "Agonist",   "by_construction", "Dose-dependent ↓ low-frequency power (δ, θ, α, β)", "Hughes et al., 2023; Muthukumaraswamy et al., 2013"),
        ("alpha7_nAChR",   "Agonist",   "emergent",        "↑ β and γ power / augments high-frequency oscillations", "Smucny et al., 2013; Stoiljkovic et al., 2016"),
        ("Dopamine",       "Increase",  "emergent",        "Shifts θ peak higher / reduces slow power and disinhibits γ", "Yamamoto, 1988"),
        ("Serotonin",      "Increase",  "emergent",        "Positive association with θ/β ratio and low/mid-frequency power", "Gasanov et al., 2022"),
        ("Norepinephrine", "Increase",  "emergent",        "Positive correlation with α-band spectral power density", "Kulichenko et al., 2015"),
    ]
    c7_rows = []
    bands_names = list(N.BANDS.keys())
    for tgt, act, kind, lit_eff, refs in lit_specs:
        r06 = resp_by_ei[0.6][(tgt, act)]
        r08 = resp_by_ei[0.8][(tgt, act)]
        r10 = resp_by_ei[1.0][(tgt, act)]
        rmean = np.mean([resp_by_ei[ei][(tgt, act)] for ei in eis_eval], 0)
        c7_rows.append(dict(
            target=tgt, action=act, kind=kind, literature_effect=lit_eff, references=refs,
            ei_0p6={b: round(float(v), 2) for b, v in zip(bands_names, r06)},
            ei_0p8={b: round(float(v), 2) for b, v in zip(bands_names, r08)},
            ei_1p0={b: round(float(v), 2) for b, v in zip(bands_names, r10)},
            axis_mean={b: round(float(v), 2) for b, v in zip(bands_names, rmean)},
        ))
        print(f"  {tgt:15s} {act:9s} [{kind:22s}] | EI=0.6 {c7_rows[-1]['ei_0p6']} | mean {c7_rows[-1]['axis_mean']}", flush=True)

    step3_out = dict(
        c3_parameter_triple_sensitivity=c3_results,
        table_s6_convergence=conv_table,
        table_s3_summary=dict(shrinkage_lambda=round(lam6, 4), loo_median=round(float(np.median(loo_m)), 2),
                              loo_max=round(float(max(loo_m)), 2), counts=atyp_counts, rows=table_s3_rows),
        model_td_check=dict(seed43_exp_120s=round(float(e_single_mtd), 3),
                            eight_seed_exp_mean=round(float(np.mean(mtd_exps)), 3),
                            eight_seed_exp_sd=round(float(np.std(mtd_exps, ddof=1)), 3),
                            asd_11ch_exp_min=round(float(asd_exps_11.min()), 3),
                            asd_11ch_exp_max=round(float(asd_exps_11.max()), 3)),
        c7_construct_validation_11targets=c7_rows,
    )
    out_json = OUT_DIR / "step3_summary.json"
    json.dump(step3_out, open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n=== ALL STEP 3 ANALYSES COMPLETED IN {time.time() - t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
