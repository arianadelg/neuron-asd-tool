# -*- coding: utf-8 -*-
"""
Step 2 comprehensive, reproducible revision analyses under td_centred + 11-channel ROI:
  1. Build/load 0.001 response grid (401 points x 4 seeds x 8 runs) and verify vs exact simulation.
  2. C2: Within- and between-subject variability of aperiodic exponent across all 6 pools (4 datasets),
         including TD E/I stability across time windows.
  3. C1/C2: Full duration curve (30-180 s) under td_centred, including top-1, both-effective, and top-5
            shortlist retention, plus window-swap decomposition (bands vs axis position).
  4. C4: Alpha-power indirect arousal check (between-subject correlation with exponent, within-session
         window A->B alpha drift and delta-alpha vs delta-exponent correlation, group-diff adjustment).
  5. C4/C5: Exact (grid-free) recalculation of SFARI ds006780 under td_centred for CAR (n=61) and
            no-CNS-medication (n=52), plus full summary table comparing Sheffield (td_centred) vs SFARI (td_centred).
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
import neuron_asd.engine as N
import explorer_core as EC
from ds006780_recommend import ComboNet, terrain_at

EI_NOISE = 0.05
N_TERRAINS = 40
SEEDS_N = 4
N_RUNS = 8
GREEDY_K = 4
FLOOR_MULT = 1.0


def icc_a1(x, y):
    Y = np.column_stack([x, y])
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def ei_class(e, ref):
    d = e - ref
    return "higher" if d < -EI_NOISE else ("lower" if d > EI_NOISE else "typical")


def norm_entropy(labels):
    c = Counter(labels)
    if len(c) <= 1:
        return 0.0
    p = np.array(list(c.values()), float) / len(labels)
    return float(-(p * np.log(p)).sum() / math.log(len(c)))


def place_td_centred(exp, sd, exp_td, sd_td):
    k = 0.4 / (4.0 * sd_td)  # TD mean +/- 2 SD -> [0.6, 1.0]; flatter -> 0.6
    c = float(np.clip(0.8 + k * (exp - exp_td), 0.6, 1.0))
    hw = max(0.02, k * sd)
    return c, hw


def lead_str(r):
    s = r.get("singles", [])
    return f"{s[0][0]} {s[0][1]}" if s else None


def top5_set(r):
    return {f"{t} {d}" for (t, d, g, c) in r.get("singles", [])[:5]}


def build_or_load_grid(grid_path: Path):
    if grid_path.exists():
        z = np.load(grid_path)
        return z["eis"], z["R"], [tuple(k.split("|")) for k in z["keys"]]
    t0 = time.time()
    eis = np.round(np.arange(0.6, 1.0 + 0.0005, 0.001), 3)
    Z = np.zeros(len(N.MOD_ORDER))
    moves = N._modulation_moves()
    seeds = list(N.RESP_SEEDS[:SEEDS_N])
    R = np.zeros((len(eis), SEEDS_N, len(moves), len(N.BANDS)))
    print(f"[grid] Building 0.001 response grid ({len(eis)} points x {SEEDS_N} seeds x {N_RUNS} runs)...", flush=True)
    for idx, ei in enumerate(eis):
        bl = terrain_at(float(ei))
        for j, sd in enumerate(seeds):
            base = N._bands_vec(bl, Z, sd, N_RUNS)
            for m_i, (nm, dr, sg, vec) in enumerate(moves):
                R[idx, j, m_i] = N._bands_vec(bl, vec, sd, N_RUNS) - base
        if (idx + 1) % 50 == 0 or idx == len(eis) - 1:
            print(f"  [grid] {idx + 1}/{len(eis)} ({time.time() - t0:.1f}s)", flush=True)
    keys = np.array([f"{nm}|{dr}" for (nm, dr, sg, vec) in moves])
    np.savez_compressed(grid_path, eis=eis, R=R, keys=keys)
    return eis, R, [tuple(k.split("|")) for k in keys]


def recommend_from_grid(bands, exp, sd, td_mean, exp_td, sd_td, eis, R, keys, sigma_b, raw_floor, net, moves_vec):
    c, hw = place_td_centred(exp, sd, exp_td, sd_td)
    lo, hi = max(0.6, c - hw), min(1.0, c + hw)
    if hi - lo < 1e-6:
        hi = min(1.0, lo + 0.02)
    idx = np.clip(np.round((np.linspace(lo, hi, N_TERRAINS) - 0.6) / 0.001).astype(int), 0, len(eis) - 1)
    ens = [{key: R[i, j, k] for k, key in enumerate(keys)} for i in idx for j in range(R.shape[1])]

    def _nl(ei, combo, thr=3.0):
        vec = np.zeros(len(N.MOD_ORDER))
        for key in combo:
            vec = vec + moves_vec[key]
        res = net.predict(np.concatenate([[ei], vec])[None, :].astype("float32"))[0]
        return res if np.linalg.norm(res) > thr else np.zeros(len(N.BANDS))

    res = EC.recommend(
        N, bands, td_mean, ens,
        sigma_b=sigma_b, raw_floor=raw_floor,
        floor_mult=FLOOR_MULT, conf_min=0.0, band_sigma=2.0, greedy_k=GREEDY_K,
        ei_center=c, nonlinear_fn=_nl,
    )
    return dict(ei_center=c, hw=hw, d0=res["d0"], singles=res["singles"][:5], combo=res["combo"],
                nonlinear_applied=res["nonlinear_applied"])


def recommend_exact(bands, exp, sd, td_mean, exp_td, sd_td, sigma_b, raw_floor, net, moves_vec):
    c, hw = place_td_centred(exp, sd, exp_td, sd_td)
    lo, hi = max(0.6, c - hw), min(1.0, c + hw)
    if hi - lo < 1e-6:
        hi = min(1.0, lo + 0.02)
    refs = [terrain_at(ei) for ei in np.linspace(lo, hi, N_TERRAINS)]
    seeds = list(N.RESP_SEEDS[:SEEDS_N])
    Z = np.zeros(len(N.MOD_ORDER))
    moves = N._modulation_moves()
    ens = []
    for bl in refs:
        for s in seeds:
            base = N._bands_vec(bl, Z, s, N_RUNS)
            ens.append({(nm, dr): N._bands_vec(bl, vec, s, N_RUNS) - base for (nm, dr, sg, vec) in moves})

    def _nl(ei, combo, thr=3.0):
        vec = np.zeros(len(N.MOD_ORDER))
        for key in combo:
            vec = vec + moves_vec[key]
        res = net.predict(np.concatenate([[ei], vec])[None, :].astype("float32"))[0]
        return res if np.linalg.norm(res) > thr else np.zeros(len(N.BANDS))

    res = EC.recommend(
        N, bands, td_mean, ens,
        sigma_b=sigma_b, raw_floor=raw_floor,
        floor_mult=FLOOR_MULT, conf_min=0.0, band_sigma=2.0, greedy_k=GREEDY_K,
        ei_center=c, nonlinear_fn=_nl,
    )
    return dict(ei_center=c, hw=hw, d0=res["d0"], gate=res["gate"],
                singles=res["singles"][:5], n_singles=len(res["singles"]),
                combo=res["combo"], nonlinear_applied=res["nonlinear_applied"],
                feasibility=[(b, need, st, (best[0] if best else None)) for (b, need, nz, st, best) in res["feasibility"]])


def main():
    t_start = time.time()
    print("=== INITIALIZING NUMBA FAST ENGINE + COMBONET ===", flush=True)
    EC.enable_fast_engine(N, verbose=True)
    sigma_b, raw_floor = EC.measure_floor(N, terrain_at, list(N.RESP_SEEDS[:SEEDS_N]), N_RUNS)
    net = ComboNet(str(REPO_DIR / "models" / "combo_ai_general.keras"))
    moves_vec = {(nm, dr): vec for (nm, dr, sg, vec) in N._modulation_moves()}
    print(f"Floor: raw={raw_floor:.4f} dB, per-band={[round(float(x), 4) for x in sigma_b]}", flush=True)

    # 1. Build/load 0.001 grid and verify vs exact Sheffield td_centred
    grid_path = OUT_DIR / "grid_001.npz"
    eis, R_grid, keys = build_or_load_grid(grid_path)

    F_coh = {}
    for coh in ("sheffield", "srm", "dortmund", "sfari"):
        raw_list = pickle.load(open(ROOT / "Revision_ds006780" / "duration" / f"feat_{coh}.pkl", "rb"))
        F_coh[coh] = {r["name"]: r for r in raw_list if "error" not in r and "A120" in r["W"]}

    # Verify grid vs exact on Sheffield td_centred
    sh_exact = pickle.load(open(ROOT / "Revision_ds006780" / "sheffield_tables" / "sheffield_td_centred.pkl", "rb"))
    sh_td = [k for k, r in F_coh["sheffield"].items() if r["group"] == "TD"]
    sh_td_mean = np.mean([F_coh["sheffield"][k]["W"]["A120"][0] for k in sh_td], 0)
    sh_exp_td = float(np.mean([F_coh["sheffield"][k]["W"]["A120"][1] for k in sh_td]))
    sh_sd_td = float(np.std([F_coh["sheffield"][k]["W"]["A120"][1] for k in sh_td], ddof=1))

    grid_matches = 0
    max_gain_diff = 0.0
    for r_ex in sh_exact["results"]:
        nm = r_ex["sub"]
        b, e, r2, sd = F_coh["sheffield"][nm]["W"]["A120"]
        r_gr = recommend_from_grid(b, e, sd, sh_td_mean, sh_exp_td, sh_sd_td, eis, R_grid, keys, sigma_b, raw_floor, net, moves_vec)
        if lead_str(r_ex) == lead_str(r_gr):
            grid_matches += 1
        if r_ex["singles"] and r_gr["singles"]:
            max_gain_diff = max(max_gain_diff, abs(r_ex["singles"][0][2] - r_gr["singles"][0][2]))
    print(f"[verify] Grid vs exact on Sheffield td_centred: {grid_matches}/28 leading match, max gain diff={max_gain_diff:.4f} dB", flush=True)

    # 2. C2: Within- and between-subject variability table across all 6 pools
    print("\n=== STEP 2A: C2 VARIABILITY ACROSS ALL 6 POOLS ===", flush=True)
    c2_pools = []
    pool_specs = [
        ("sheffield", "ASD", "Sheffield (ORDA) autistic adults", "eyes closed", 70),
        ("sheffield", "TD",  "Sheffield (ORDA) TD adults",       "eyes closed", 70),
        ("srm",       "TD",  "SRM (ds003775) TD adults",         "eyes closed", 120),
        ("dortmund",  "TD",  "Dortmund (ds005385) TD adults",    "eyes closed", 90),
        ("sfari",     "ASD", "SFARI (ds006780) autistic children", "eyes open", 120),
        ("sfari",     "TD",  "SFARI (ds006780) TD children",     "eyes open",   120),
    ]
    for coh, grp, label, cond, pair_L in pool_specs:
        F = F_coh[coh]
        td_subs = [k for k, r in F.items() if r["group"] == "TD"]
        td_ref_exp = float(np.mean([F[k]["W"]["A120"][1] for k in td_subs]))
        subs = sorted(k for k, r in F.items() if r["group"] == grp)
        exps = np.array([F[k]["W"]["A120"][1] for k in subs])
        r2s = np.array([F[k]["W"]["A120"][2] for k in subs])
        mAs = np.array([F[k]["W"]["A120"][3] for k in subs])  # 6-window SD (ddof=0, as used by Margin A)
        mAs_ddof1 = mAs * math.sqrt(6.0 / 5.0)

        # Longest non-overlapping pair test-retest for THIS group specifically
        psubs = [k for k in subs if f"A{pair_L}" in F[k]["W"] and f"B{pair_L}" in F[k]["W"]]
        x = np.array([F[k]["W"][f"A{pair_L}"][1] for k in psubs])
        y = np.array([F[k]["W"][f"B{pair_L}"][1] for k in psubs])
        # For TD pools, compare each TD subject against leave-one-out TD mean (or full TD mean; check both!)
        cls_agree_full = float(np.mean([ei_class(a, td_ref_exp) == ei_class(b, td_ref_exp) for a, b in zip(x, y)]))
        if grp == "TD":
            loo_refs = [float(np.mean([F[o]["W"]["A120"][1] for o in td_subs if o != k])) for k in psubs]
            cls_agree_loo = float(np.mean([ei_class(a, rf) == ei_class(b, rf) for a, b, rf in zip(x, y, loo_refs)]))
        else:
            cls_agree_loo = cls_agree_full

        entry = dict(
            cohort=coh, group=grp, label=label, condition=cond, n=len(subs),
            exp_mean=float(exps.mean()), exp_between_sd=float(exps.std(ddof=1)),
            exp_median=float(np.median(exps)),
            exp_iqr=[float(np.percentile(exps, 25)), float(np.percentile(exps, 75))],
            exp_range=[float(exps.min()), float(exps.max())],
            r2_mean=float(r2s.mean()), r2_median=float(np.median(r2s)), r2_min=float(r2s.min()),
            marginA_median=float(np.median(mAs)),
            marginA_iqr=[float(np.percentile(mAs, 25)), float(np.percentile(mAs, 75))],
            marginA_range=[float(mAs.min()), float(mAs.max())],
            within_sd_ddof1_median=float(np.median(mAs_ddof1)),
            within_to_between_ratio=float(np.median(mAs) / exps.std(ddof=1)),
            pair_window_s=pair_L, pair_n=len(psubs),
            pair_icc=icc_a1(x, y), pair_r=float(np.corrcoef(x, y)[0, 1]),
            pair_mad=float(np.median(np.abs(x - y))),
            pair_signed_drift_mean=float(np.mean(y - x)),
            pair_within_2marginA=float(np.mean(np.abs(x - y) <= 2.0 * np.maximum([F[k]["W"][f"A{pair_L}"][3] for k in psubs], 0.02))),
            pair_class_agree=cls_agree_full,
            pair_class_agree_loo=cls_agree_loo,
        )
        # If SFARI, also add 180s pair stats
        if coh == "sfari":
            ps180 = [k for k in subs if "A180" in F[k]["W"] and "B180" in F[k]["W"]]
            x180 = np.array([F[k]["W"]["A180"][1] for k in ps180])
            y180 = np.array([F[k]["W"]["B180"][1] for k in ps180])
            entry["pair180_n"] = len(ps180)
            entry["pair180_icc"] = icc_a1(x180, y180)
            entry["pair180_mad"] = float(np.median(np.abs(x180 - y180)))
            entry["pair180_class_agree"] = float(np.mean([ei_class(a, td_ref_exp) == ei_class(b, td_ref_exp) for a, b in zip(x180, y180)]))
        c2_pools.append(entry)
        print(f"  {label:38s} (n={entry['n']:2d}): exp={entry['exp_mean']:.3f}+/-{entry['exp_between_sd']:.3f}, "
              f"MarginA med={entry['marginA_median']:.3f} (ratio={entry['within_to_between_ratio']:.2f}), "
              f"{pair_L}s ICC={entry['pair_icc']:.2f}, class_agree={entry['pair_class_agree']*100:.0f}%", flush=True)

    # 3. C1/C2: Full duration metrics + top-5 retention + Window-Swap Decomposition
    print("\n=== STEP 2B: DURATION SHORTLIST RETENTION & WINDOW-SWAP DECOMPOSITION ===", flush=True)
    duration_detailed = {}
    for coh in ("sheffield", "sfari"):
        rec_list = pickle.load(open(ROOT / "Revision_ds006780" / "duration" / f"rec_{coh}.pkl", "rb"))
        R_map = {(r["name"], r["w"], r["mode"]): r for r in rec_list}
        F = F_coh[coh]
        asd_subs = sorted(k for k, r in F.items() if r["group"] == "ASD")
        td_subs = sorted(k for k, r in F.items() if r["group"] == "TD")
        td_ref = float(np.mean([F[k]["W"]["A120"][1] for k in td_subs]))
        Ls = (30, 60, 70) if coh == "sheffield" else (30, 60, 90, 120, 180)
        rows = []
        for L in Ls:
            ks_all = [k for k in F if f"A{L}" in F[k]["W"] and f"B{L}" in F[k]["W"]]
            ks_asd = [k for k in asd_subs if f"A{L}" in F[k]["W"] and f"B{L}" in F[k]["W"]]
            ks_td  = [k for k in td_subs  if f"A{L}" in F[k]["W"] and f"B{L}" in F[k]["W"]]
            x_all = np.array([F[k]["W"][f"A{L}"][1] for k in ks_all])
            y_all = np.array([F[k]["W"][f"B{L}"][1] for k in ks_all])
            x_td  = np.array([F[k]["W"][f"A{L}"][1] for k in ks_td])
            y_td  = np.array([F[k]["W"][f"B{L}"][1] for k in ks_td])

            A_tdc = [R_map[(k, f"A{L}", "td_centred")] for k in ks_asd]
            B_tdc = [R_map[(k, f"B{L}", "td_centred")] for k in ks_asd]
            both_idx = [i for i in range(len(ks_asd)) if lead_str(A_tdc[i]) and lead_str(B_tdc[i])]
            same_all = float(np.mean([lead_str(a) == lead_str(b) for a, b in zip(A_tdc, B_tdc)]))
            same_both = float(np.mean([lead_str(A_tdc[i]) == lead_str(B_tdc[i]) for i in both_idx])) if both_idx else None
            in_top5_ab = float(np.mean([lead_str(A_tdc[i]) in top5_set(B_tdc[i]) for i in both_idx])) if both_idx else None
            top5_jaccard = float(np.mean([
                len(top5_set(A_tdc[i]) & top5_set(B_tdc[i])) / len(top5_set(A_tdc[i]) | top5_set(B_tdc[i]))
                for i in both_idx
            ])) if both_idx else None

            rows.append(dict(
                L=L, n_all=len(ks_all), n_asd=len(ks_asd), n_td=len(ks_td),
                icc_all=icc_a1(x_all, y_all), icc_td=icc_a1(x_td, y_td),
                class_agree_asd=float(np.mean([ei_class(F[k]["W"][f"A{L}"][1], td_ref) == ei_class(F[k]["W"][f"B{L}"][1], td_ref) for k in ks_asd])),
                class_agree_td=float(np.mean([ei_class(F[k]["W"][f"A{L}"][1], td_ref) == ei_class(F[k]["W"][f"B{L}"][1], td_ref) for k in ks_td])),
                lead_agree_td_centred=same_all,
                n_both_effective=len(both_idx),
                lead_agree_when_both_eff=same_both,
                lead_in_other_top5=in_top5_ab,
                top5_jaccard=top5_jaccard,
            ))
            print(f"  {coh:9s} L={L:3d}s: ICC_all={rows[-1]['icc_all']:.2f} (TD ICC={rows[-1]['icc_td']:.2f}, TD class={rows[-1]['class_agree_td']*100:.0f}%), "
                  f"ASD lead_agree={same_all*100:.0f}% (both_eff={same_both*100:.0f}%, in_top5={in_top5_ab*100:.0f}%)", flush=True)
        duration_detailed[coh] = rows

    # Window-swap decomposition under td_centred (Sheffield 70s, SRM 120s LOO, SFARI 120s & 180s)
    swap_results = {}
    for coh, wA, wB in [("sheffield", "A70", "B70"), ("srm", "A120", "B120"), ("sfari", "A120", "B120"), ("sfari", "A180", "B180")]:
        F = F_coh[coh]
        test_subs = sorted(k for k, r in F.items() if r["group"] == ("TD" if coh == "srm" else "ASD") and wA in r["W"] and wB in r["W"])
        td_subs = sorted(k for k, r in F.items() if r["group"] == "TD")
        same_full, same_fixed_pos, same_fixed_bands = [], [], []
        for k in test_subs:
            pool_td = [x for x in td_subs if x != k]
            td_m = np.mean([F[x]["W"]["A120"][0] for x in pool_td], 0)
            e_td = float(np.mean([F[x]["W"]["A120"][1] for x in pool_td]))
            s_td = float(np.std([F[x]["W"]["A120"][1] for x in pool_td], ddof=1))
            bA, eA, _, sA = F[k]["W"][wA]
            bB, eB, _, sB = F[k]["W"][wB]
            rA  = recommend_from_grid(bA, eA, sA, td_m, e_td, s_td, eis, R_grid, keys, sigma_b, raw_floor, net, moves_vec)
            rB  = recommend_from_grid(bB, eB, sB, td_m, e_td, s_td, eis, R_grid, keys, sigma_b, raw_floor, net, moves_vec)
            rBp = recommend_from_grid(bB, eA, sA, td_m, e_td, s_td, eis, R_grid, keys, sigma_b, raw_floor, net, moves_vec)  # new bands, same pos
            rBb = recommend_from_grid(bA, eB, sB, td_m, e_td, s_td, eis, R_grid, keys, sigma_b, raw_floor, net, moves_vec)  # same bands, new pos
            same_full.append(lead_str(rA) == lead_str(rB))
            same_fixed_pos.append(lead_str(rA) == lead_str(rBp))
            same_fixed_bands.append(lead_str(rA) == lead_str(rBb))
        swap_results[f"{coh}_{wA}_{wB}"] = dict(
            n=len(test_subs),
            agree_A_vs_B=float(np.mean(same_full)),
            agree_fixed_axis_new_bands=float(np.mean(same_fixed_pos)),
            agree_fixed_bands_new_axis=float(np.mean(same_fixed_bands)),
        )
        print(f"  [swap] {coh:9s} {wA}/{wB} (n={len(test_subs)}): A vs B={np.mean(same_full)*100:.1f}%, "
              f"fixed_pos+new_bands={np.mean(same_fixed_pos)*100:.1f}%, fixed_bands+new_pos={np.mean(same_fixed_bands)*100:.1f}%", flush=True)

    # 4. C4: Alpha-power indirect arousal check
    print("\n=== STEP 2C: C4 ALPHA-POWER AROUSAL CHECK ===", flush=True)
    alpha_results = {}
    for coh, grp, label, cond, pair_L in pool_specs:
        F = F_coh[coh]
        subs = sorted(k for k, r in F.items() if r["group"] == grp)
        # alpha is index 2 of [delta, theta, alpha, beta, gamma]; note bands are already overall-mean aligned,
        # and let's also compute relative alpha = alpha - mean(5 bands)
        alpha_aligned = np.array([F[k]["W"]["A120"][0][2] for k in subs])
        alpha_rel = np.array([F[k]["W"]["A120"][0][2] - F[k]["W"]["A120"][0].mean() for k in subs])
        exps = np.array([F[k]["W"]["A120"][1] for k in subs])
        r_al, p_al = stats.pearsonr(alpha_rel, exps)

        psubs = [k for k in subs if f"A{pair_L}" in F[k]["W"] and f"B{pair_L}" in F[k]["W"]]
        aA = np.array([F[k]["W"][f"A{pair_L}"][0][2] - F[k]["W"][f"A{pair_L}"][0].mean() for k in psubs])
        aB = np.array([F[k]["W"][f"B{pair_L}"][0][2] - F[k]["W"][f"B{pair_L}"][0].mean() for k in psubs])
        eA = np.array([F[k]["W"][f"A{pair_L}"][1] for k in psubs])
        eB = np.array([F[k]["W"][f"B{pair_L}"][1] for k in psubs])
        da = aB - aA
        de = eB - eA
        r_d, p_d = stats.pearsonr(da, de)
        t_stat, p_drift = stats.ttest_1samp(da, 0.0)

        alpha_results[f"{coh}_{grp}"] = dict(
            label=label, n=len(subs),
            alpha_aligned_mean=float(alpha_aligned.mean()), alpha_aligned_sd=float(alpha_aligned.std(ddof=1)),
            alpha_rel_mean=float(alpha_rel.mean()), alpha_rel_sd=float(alpha_rel.std(ddof=1)),
            corr_alpha_exp_r=float(r_al), corr_alpha_exp_p=float(p_al),
            pair_L=pair_L, pair_n=len(psubs),
            alpha_drift_B_minus_A_mean=float(da.mean()), alpha_drift_sd=float(da.std(ddof=1)), alpha_drift_p=float(p_drift),
            corr_delta_alpha_delta_exp_r=float(r_d), corr_delta_alpha_delta_exp_p=float(p_d),
        )
        print(f"  {label:38s}: rel_alpha={alpha_rel.mean():+.2f}+/-{alpha_rel.std(ddof=1):.2f} dB, "
              f"r(alpha,exp)={r_al:+.2f} (p={p_al:.3f}), drift B-A={da.mean():+.2f} dB (p={p_drift:.3f}), r(dAlpha,dExp)={r_d:+.2f}", flush=True)

    # Also check group diff (ASD vs TD) in Sheffield and SFARI before vs after controlling for relative alpha power
    for coh in ("sheffield", "sfari"):
        F = F_coh[coh]
        subs = sorted(F.keys())
        y = np.array([F[k]["W"]["A120"][1] for k in subs])
        g = np.array([1.0 if F[k]["group"] == "ASD" else 0.0 for k in subs])
        al = np.array([F[k]["W"]["A120"][0][2] - F[k]["W"]["A120"][0].mean() for k in subs])
        X0 = np.column_stack([np.ones(len(y)), g])
        b0, *_ = np.linalg.lstsq(X0, y, rcond=None)
        se0 = math.sqrt(((y - X0 @ b0) ** 2).sum() / (len(y) - 2) * np.linalg.inv(X0.T @ X0)[1, 1])
        X1 = np.column_stack([np.ones(len(y)), g, al])
        b1, *_ = np.linalg.lstsq(X1, y, rcond=None)
        se1 = math.sqrt(((y - X1 @ b1) ** 2).sum() / (len(y) - 3) * np.linalg.inv(X1.T @ X1)[1, 1])
        alpha_results[f"{coh}_group_diff_alpha_adjusted"] = dict(
            unadjusted=[float(b0[1]), se0],
            alpha_adjusted=[float(b1[1]), se1],
            alpha_coef=float(b1[2]),
        )
        print(f"  [{coh}] ASD-TD exp diff: unadjusted={b0[1]:+.3f} (SE {se0:.3f}) -> alpha-adjusted={b1[1]:+.3f} (SE {se1:.3f})", flush=True)

    # 5. C4 & C5: Complete SFARI ds006780 under td_centred (exact simulation for CAR and nomed, plus verify nat & retest)
    print("\n=== STEP 2D: SFARI DS006780 EXACT RECALCULATION UNDER TD_CENTRED (NAT, RETEST, CAR, NOMED) ===", flush=True)
    sf_feats_raw = {r["sub"]: r for r in pickle.load(open(ROOT / "Revision_ds006780" / "results" / "features.pkl", "rb"))
                    if "error" not in r and "nat" in r}
    sf_csv = {r["Subject"]: r for r in csv.DictReader(open(ROOT / "Revision_ds006780" / "results" / "ds006780_per_subject_features.csv", encoding="utf-8"))}
    sf_asd = sorted(s for s in sf_feats_raw if sf_csv[s]["Group"] == "ASD")
    sf_td  = sorted(s for s in sf_feats_raw if sf_csv[s]["Group"] == "TD")
    sf_nomed = sorted(s for s in sf_asd if sf_csv[s]["CNS-active medication"] == "no")

    # Load existing exact td_centred primary & retest
    rec_sf_nat = pickle.load(open(ROOT / "Revision_ds006780" / "results" / "rec_nat_td_centred_primary.pkl", "rb"))
    rec_sf_ret = pickle.load(open(ROOT / "Revision_ds006780" / "results" / "rec_nat_td_centred_retest.pkl", "rb"))

    # Run exact td_centred CAR on SFARI (61 ASD vs 40 TD CAR reference)
    car_cache = OUT_DIR / "rec_sfari_car_td_centred.pkl"
    if car_cache.exists():
        rec_sf_car = pickle.load(open(car_cache, "rb"))
    else:
        t0 = time.time()
        td_m_car = np.mean([sf_feats_raw[s]["car"][0] for s in sf_td], 0)
        e_td_car = float(np.mean([sf_feats_raw[s]["car"][1] for s in sf_td]))
        s_td_car = float(np.std([sf_feats_raw[s]["car"][1] for s in sf_td], ddof=1))
        out_car = []
        for idx, s in enumerate(sf_asd):
            b, e, _, sd = sf_feats_raw[s]["car"]
            r = recommend_exact(b, e, sd, td_m_car, e_td_car, s_td_car, sigma_b, raw_floor, net, moves_vec)
            r["sub"] = s; r["exp"] = e; r["sd"] = sd
            out_car.append(r)
            if (idx + 1) % 15 == 0 or idx == len(sf_asd) - 1:
                print(f"  [SFARI CAR td_centred] {idx + 1}/{len(sf_asd)} ({time.time() - t0:.1f}s)", flush=True)
        rec_sf_car = dict(ref="car", axis="td_centred", exp_td=e_td_car, sd_td=s_td_car, td_mean=td_m_car, results=out_car)
        pickle.dump(rec_sf_car, open(car_cache, "wb"))

    # Summarize SFARI td_centred across all 4 runs + write CSV tables for SFARI td_centred
    def summarize_rec(results_list):
        leads = [lead_str(r) for r in results_list]
        eff = [l for l in leads if l]
        combos = [r for r in results_list if len(r["combo"][0]) >= 2]
        reds = [100.0 * r["combo"][1] / r["d0"] for r in combos if r["d0"] > 0]
        gains_s = [r["singles"][0][2] for r in results_list if r["singles"]]
        confs_s = [r["singles"][0][3] for r in results_list if r["singles"]]
        return dict(
            n=len(results_list),
            at_bounds=int(sum(r["ei_center"] in (0.6, 1.0) for r in results_list)),
            n_effective_single=len(eff),
            single_gain_median=float(np.median(gains_s)) if gains_s else None,
            single_gain_range=[float(min(gains_s)), float(max(gains_s))] if gains_s else None,
            single_conf_median=float(np.median(confs_s)) if confs_s else None,
            single_conf_range=[float(min(confs_s)), float(max(confs_s))] if confs_s else None,
            n_effective_combo=len(combos),
            combo_reduction_median=float(np.median(reds)) if reds else None,
            combo_reduction_range=[float(min(reds)), float(max(reds))] if reds else None,
            leading=dict(Counter(eff).most_common()),
            n_distinct_leading=len(set(eff)),
            entropy=norm_entropy(eff),
            d0_median=float(np.median([r["d0"] for r in results_list])),
            d0_range=[float(min(r["d0"] for r in results_list)), float(max(r["d0"] for r in results_list))],
        )

    A_nat = {r["sub"]: r for r in rec_sf_nat["results"]}
    A_ret = {r["sub"]: r for r in rec_sf_ret["results"]}
    A_car = {r["sub"]: r for r in rec_sf_car["results"]}

    def pair_agree(D1, D2):
        ks = sorted(k for k in D1 if k in D2)
        both = [k for k in ks if lead_str(D1[k]) and lead_str(D2[k])]
        return dict(
            n=len(ks),
            same_leading=float(np.mean([lead_str(D1[k]) == lead_str(D2[k]) for k in ks])),
            n_same=int(sum(lead_str(D1[k]) == lead_str(D2[k]) for k in ks)),
            n_both_effective=len(both),
            same_when_both=float(np.mean([lead_str(D1[k]) == lead_str(D2[k]) for k in both])) if both else None,
            in_other_top5=float(np.mean([lead_str(D1[k]) in top5_set(D2[k]) for k in both])) if both else None,
            effective_status_agree=float(np.mean([bool(lead_str(D1[k])) == bool(lead_str(D2[k])) for k in ks])),
        )

    # Note: under td_centred, axis depends ONLY on the 40 TD children!
    # Therefore, excluding the 9 CNS-medicated ASD children changes exp_td and sd_td by 0.000
    # and leaves every unmedicated child's recommendation 100% identical (52/52)!
    nomed_res = [A_nat[s] for s in sf_nomed]

    sfari_td_centred_summary = dict(
        nat_primary=summarize_rec(rec_sf_nat["results"]),
        nat_retest=summarize_rec(rec_sf_ret["results"]),
        car_primary=summarize_rec(rec_sf_car["results"]),
        nat_nomed=summarize_rec(nomed_res),
        retest_vs_primary=pair_agree(A_nat, A_ret),
        car_vs_nat=pair_agree(A_nat, A_car),
        nomed_axis_shift=0.0,
        nomed_unchanged_count=len(nomed_res),
        sheffield_td_centred=summarize_rec(sh_exact["results"]),
    )

    # Save SFARI td_centred CSV tables
    t1, t2, s7 = [], [], []
    for r in rec_sf_nat["results"]:
        if r["singles"]:
            t, d, g, c = r["singles"][0]
            t1.append((r["sub"], f"{t} {d}", f"{g:.2f}", f"{c:.2f}"))
            for rk, (t, d, g, c) in enumerate(r["singles"][:5], 1):
                s7.append((r["sub"] if rk == 1 else "", rk, f"{t} {d}", f"{g:.2f}", f"{c:.2f}"))
        else:
            t1.append((r["sub"], "No effective single modulation", "—", "—"))
            s7.append((r["sub"], "—", "no effective single modulation", "—", "—"))
        mv, cg, cc = r["combo"]
        if len(mv) >= 2:
            t2.append((r["sub"], " + ".join(f"{a} {b}" for a, b in mv), f"{cg:.2f}", f"{cc:.2f}", f"{100.0 * cg / r['d0']:.0f}%"))
        else:
            t2.append((r["sub"], "No effective combination", "—", "—", "—"))
    for fn, hdr, rows in [
        ("ds006780_td_centred_table1.csv", ["Subject", "Leading single modulation", "Gain (dB)", "Confidence"], t1),
        ("ds006780_td_centred_table2.csv", ["Subject", "Optimal combination", "Total gain (dB)", "Confidence", "Reduction"], t2),
        ("ds006780_td_centred_tableS7_top5.csv", ["Subject", "Rank", "Modulation (target - direction)", "Gain (dB)", "Confidence"], s7),
    ]:
        with open(OUT_DIR / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)

    all_step2 = dict(
        grid_vs_exact_sheffield=dict(matches=grid_matches, n=28, max_gain_diff_db=max_gain_diff),
        c2_variability_by_pool=c2_pools,
        c1_c2_duration_detailed=duration_detailed,
        window_swap_decomposition=swap_results,
        c4_alpha_arousal=alpha_results,
        c5_sfari_and_sheffield_td_centred=sfari_td_centred_summary,
    )
    out_json = OUT_DIR / "step2_summary.json"
    json.dump(all_step2, open(out_json, "w", encoding="utf-8"), indent=2)
    print(f"\n=== ALL STEP 2 ANALYSES COMPLETED IN {time.time() - t_start:.1f}s -> {out_json} ===", flush=True)
    print("SFARI td_centred CAR vs NAT:", sfari_td_centred_summary["car_vs_nat"], flush=True)
    print("SFARI td_centred Retest vs Primary:", sfari_td_centred_summary["retest_vs_primary"], flush=True)
    print("Sheffield td_centred summary:", sfari_td_centred_summary["sheffield_td_centred"], flush=True)


if __name__ == "__main__":
    main()
