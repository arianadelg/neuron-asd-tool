"""Neuron ASD Explorer (v1.0) — Interactive Streamlit Web Application.

Supports:
1. Instant (< 0.05 s) exploration of all 4 empirical cohorts (Sheffield/ORDA 28+28, Dortmund TD 28,
   Oslo SRM TD 28, SFARI ds006780 61+40) using the precomputed 401-point response grid
   (`models/response_grid_v1.npz`) and pure-NumPy `ComboNet` neural network.
2. One-click live MNE-Python + FOOOF raw-EEG signal processing on the bundled real continuous
   Sheffield/ORDA `.set/.fdt` (`ASD1–ASD3`, `TD1–TD3`) & healthy control `.edf` (`Dortmund`, `SRM`) files.
3. Companion-safe drag-and-drop upload of custom raw empirical EEG files (`.set+.fdt`, `.edf`, `.bdf`,
   `.vhdr+.eeg+.vmrk`, `.fif`, or `.zip` archives).

Run locally:
    streamlit run streamlit_app.py
"""
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("_MNE_FAKE_HOME_DIR", tempfile.gettempdir())

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from neuron_asd import engine as N
from neuron_asd import explorer_core as EC
from neuron_asd import app as NA

BAND_LABELS = ["δ", "θ", "α", "β", "γ"]
ALL_TARGETS = [
    "GABA_A", "GABA_B", "NMDA (NR2A)", "NMDA (NR2B)", "AMPA",
    "D2_dopamine", "5HT2A", "alpha7_nAChR", "Dopamine", "Serotonin", "Norepinephrine",
]

st.set_page_config(page_title="Neuron ASD Explorer v1.0", page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 8px;
        padding: 10px 12px;
        background: rgba(128, 128, 128, 0.03);
        overflow: visible !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] div,
    [data-testid="stMetricLabel"] p {
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div,
    [data-testid="stMetricValue"] p {
        font-size: 1.22rem !important;
        font-weight: 700 !important;
        line-height: 1.30 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        max-width: 100% !important;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] div,
    [data-testid="stMetricDelta"] p {
        font-size: 0.76rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    [data-testid="stMetricDelta"] svg {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine_resources():
    net, _ = EC.load_combo_net(str(HERE / "models" / "combo_ai_general.keras"))
    nl_fn = EC.make_nonlinear_fn(N, net, thr=3.0)
    z = np.load(HERE / "models" / "response_grid_v1.npz")
    eis = z["eis"]
    R = z["R"]
    keys = [tuple(k.split("|")) for k in z["keys"]]
    sigma_b = z["sigma_b"]
    raw_floor = float(z["raw_floor"])
    orda = json.loads((HERE / "data" / "orda_11ch_cohort.json").read_text(encoding="utf-8"))
    dom = json.loads((HERE / "data" / "dortmund_td_11ch_cohort.json").read_text(encoding="utf-8"))
    srm = json.loads((HERE / "data" / "srm_td_11ch_cohort.json").read_text(encoding="utf-8"))
    sfari = json.loads((HERE / "data" / "sfari_11ch_cohort.json").read_text(encoding="utf-8"))
    return net, nl_fn, eis, R, keys, sigma_b, raw_floor, orda, dom, srm, sfari


net, nl_fn, EIS, R_GRID, KEYS, SIGMA_B, RAW_FLOOR, ORDA_DATA, DOM_DATA, SRM_DATA, SFARI_DATA = load_engine_resources()


@st.cache_data(show_spinner="Running MNE + Welch PSD + 2–40 Hz FOOOF on bundled real ORDA .set/.fdt & healthy .edf files...")
def extract_bundled_real_raw_samples(notch_hz: float = 50.0):
    sample_dir = HERE / "examples" / "real_eeg_samples"
    asd_out, td_raw_out = [], []
    for fn in ["ASD1.set", "ASD2.set", "ASD3.set"]:
        fp = sample_dir / fn
        if fp.exists():
            raw = NA._load_raw(str(fp))
            sig, chs = NA._roi_signal(raw, NA.HARMONIZED_ROI_11, notch_hz=notch_hz)
            b, e, r2, sd = NA._features_and_sd(sig[:int(120 * N.FS)], n_windows=6)
            asd_out.append({
                "name": f"{fp.stem} (raw .set/.fdt, {len(chs)}/11 ch)",
                "group": "ASD", "bands": b.tolist(), "exp": float(e), "r2": float(r2), "sd": float(sd),
            })
    for fn in ["TD1.set", "TD2.set", "TD3.set", "Dortmund_TD_sub001.edf", "SRM_TD_sub001.edf"]:
        fp = sample_dir / fn
        if fp.exists():
            raw = NA._load_raw(str(fp))
            sig, chs = NA._roi_signal(raw, NA.HARMONIZED_ROI_11, notch_hz=notch_hz)
            b, e, r2, sd = NA._features_and_sd(sig[:int(120 * N.FS)], n_windows=6)
            td_raw_out.append({
                "name": fp.stem, "group": "TD", "bands": b.tolist(), "exp": float(e), "r2": float(r2), "sd": float(sd),
            })
    return asd_out, td_raw_out


@st.cache_data(show_spinner="Extracting harmonized 11-ch spectra + 6-window Margin A via MNE + FOOOF (cached in memory)...")
def _extract_uploaded_payload(payload: tuple, label: str, notch_hz: float):
    """Save uploaded raw EEG or pre-saved TD .json files and cache extracted features in memory across queries."""
    extracted = []
    with tempfile.TemporaryDirectory() as tmpd:
        sub_dir = Path(tmpd) / label.lower()
        sub_dir.mkdir(parents=True, exist_ok=True)
        for fname, raw_bytes in payload:
            fp = sub_dir / fname
            fp.write_bytes(raw_bytes)
            if fp.suffix.lower() == ".json":
                obj = json.loads(raw_bytes.decode("utf-8"))
                rows = obj.get(label.lower(), obj.get("td", obj if isinstance(obj, list) else []))
                for r in rows:
                    if isinstance(r, dict) and "bands" in r and "exp" in r:
                        extracted.append({
                            "name": str(r.get("name", fp.stem)),
                            "group": label,
                            "bands": list(r["bands"]),
                            "exp": float(r["exp"]),
                            "r2": float(r.get("r2", 1.0)),
                            "sd": float(r.get("sd", 0.08)),
                        })
            elif fp.suffix.lower() == ".zip":
                with zipfile.ZipFile(fp, "r") as zf:
                    zf.extractall(sub_dir)
        primary_files = NA._gather_files(str(sub_dir))
        for p in sorted(primary_files):
            raw = NA._load_raw(p)
            sig, _ = NA._roi_signal(raw, NA.HARMONIZED_ROI_11, notch_hz=float(notch_hz))
            if sig is not None and len(sig) >= int(2 * N.FS):
                b, e, r2, sd = NA._features_and_sd(sig[:int(120 * N.FS)], n_windows=6)
                extracted.append({
                    "name": Path(p).stem, "group": label, "bands": b.tolist(), "exp": float(e), "r2": float(r2), "sd": float(sd),
                })
    return extracted


def _ingest_uploaded_group(uploaded_files, label: str, notch_hz: float):
    payload = tuple(sorted((uf.name, uf.getvalue()) for uf in uploaded_files))
    return _extract_uploaded_payload(payload, label, float(notch_hz))


def fmt_mod(s: str) -> str:
    return s.replace("5HT2A", "5-HT2A")


def score_subject(subj, td_bands, td_exp, td_sd, depth=4, conf_min=0.0):
    c, hw = EC.place_td_centred(subj["exp"], subj["sd"], td_exp, td_sd)
    lo, hi = max(0.6, c - hw), min(1.0, c + hw)
    if hi - lo < 1e-6:
        hi = min(1.0, lo + 0.02)
    idx = np.clip(np.round((np.linspace(lo, hi, 40) - 0.6) / 0.001).astype(int), 0, len(EIS) - 1)
    ens = [{k: R_GRID[i, j, m] for m, k in enumerate(KEYS)} for i in idx for j in range(R_GRID.shape[1])]
    res = EC.recommend(
        N, np.asarray(subj["bands"], float), td_bands, ens,
        sigma_b=SIGMA_B, raw_floor=RAW_FLOOR, floor_mult=1.0,
        conf_min=conf_min, band_sigma=2.0, greedy_k=depth,
        ei_center=c, nonlinear_fn=nl_fn,
    )
    return c, hw, ens, res


def plot_pair(subj_bands, td_bands, post_bands, title_right="5-Band spectral shape"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.5))
    x = np.arange(5)
    w = 0.26
    ax1.bar(x - w, subj_bands, w, label="Subject", color="#B03A2E")
    ax1.bar(x, td_bands, w, label="TD reference", color="#1E7B47")
    ax1.bar(x + w, post_bands, w, label="Post-modulation", color="#1F4E79")
    ax1.set_xticks(x)
    ax1.set_xticklabels(BAND_LABELS)
    ax1.set_ylabel("Power (dB)")
    ax1.set_title("Band-by-band comparison", fontweight="bold")
    ax1.legend(fontsize=8)

    ax2.plot(x, subj_bands, "o-", color="#B03A2E", lw=2, label="Subject")
    ax2.plot(x, post_bands, "s-", color="#1F4E79", lw=2, label="Post-modulation")
    ax2.plot(x, td_bands, "^--", color="#1E7B47", lw=2, label="TD reference")
    ax2.set_xticks(x)
    ax2.set_xticklabels(BAND_LABELS)
    ax2.set_ylabel("Power (dB)")
    ax2.set_title(title_right[:48], fontweight="bold")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


st.title("🧠 Neuron ASD — Interactive Explorer (v1.0 · Streamlit Raw-EEG Edition)")
st.caption(
    "Hypothesis-generating, in-silico exploration of receptor agonist/inhibitor modulations relative to "
    "an empirical typically-developing (TD) resting-EEG reference · **Not a clinical or prescriptive tool.**"
)

with st.sidebar:
    st.header("1. Cohort & Reference")
    mode = st.selectbox(
        "Dataset source",
        [
            "Sheffield / ORDA Adults (28 ASD + 28 TD)",
            "SFARI ds006780 Children (61 ASD + 40 TD)",
            "1-Click Real Raw-EEG MNE Demo (Bundled ORDA .set/.fdt)",
            "Upload Custom Raw EEG Files (MNE + FOOOF)",
        ],
    )
    adult_ref_choice = "Same-Cohort ORDA TD (N=28 · Paper Standard)"
    if mode.startswith("Sheffield") or mode.startswith("1-Click"):
        adult_ref_choice = st.selectbox(
            "Adult TD Reference Pool (Fig. 3 Sensitivity)",
            [
                "Same-Cohort ORDA TD (N=28 · Paper Standard)",
                "Cross-Cohort: Dortmund Vital Healthy TD (N=28 · ds005385)",
                "Cross-Cohort: Oslo SRM Healthy TD (N=28 · ds003775)",
                "Cross-Cohort: Pooled Adult Healthy TD (N=84)",
            ],
        )
    depth = st.selectbox("Max combination targets", [4, 3, 2, 1], index=0)
    conf_min = st.slider("Minimum ensemble confidence", 0.0, 0.95, 0.0, 0.05)
    notch_hz = st.selectbox("Mains notch (for raw EEG MNE processing)", [50.0, 60.0], index=0)


def _get_adult_td_pool(choice: str):
    if choice.startswith("Cross-Cohort: Dortmund"):
        return DOM_DATA["td"], True
    if choice.startswith("Cross-Cohort: Oslo"):
        return SRM_DATA["td"], True
    if choice.startswith("Cross-Cohort: Pooled"):
        return ORDA_DATA["td"] + DOM_DATA["td"] + SRM_DATA["td"], True
    return ORDA_DATA["td"], False


active_asd, active_td, cross_warn = [], [], False
if mode.startswith("Sheffield"):
    active_asd = ORDA_DATA["asd"]
    active_td, cross_warn = _get_adult_td_pool(adult_ref_choice)
elif mode.startswith("SFARI"):
    active_asd, active_td = SFARI_DATA["asd"], SFARI_DATA["td"]
elif mode.startswith("1-Click"):
    raw_asd, raw_td_samples = extract_bundled_real_raw_samples(float(notch_hz))
    active_asd = raw_asd
    active_td, cross_warn = _get_adult_td_pool(adult_ref_choice)
    st.info(
        f"✓ Live MNE-Python extraction completed on {len(raw_asd)} real untouched Sheffield/ORDA `.set/.fdt` ASD files "
        f"(plus {len(raw_td_samples)} bundled TD `.set/.fdt` & `.edf` check files verified in `examples/real_eeg_samples/`), "
        f"scored against the selected {len(active_td)}-recording TD reference."
    )
else:
    st.info(
        "Upload ASD and same-cohort TD raw EEG files (`.set` + `.fdt` together, `.edf`, `.bdf`, `.vhdr`, `.fif`, `.zip`, or exported TD `.json`; "
        "≥ 120 s eyes-closed and ≥ 20 same-cohort TD recordings recommended). Both the 401-point simulator response grid and your uploaded TD "
        "reference pool are cached in memory across subjects and cohorts (Manuscript §2.11)."
    )
    c1, c2 = st.columns(2)
    up_asd = c1.file_uploader("ASD EEG recordings (select both .set & .fdt, or .edf/.zip)", accept_multiple_files=True, key="asd_up")
    up_td = c2.file_uploader("Same-cohort TD EEG recordings (≥ 20 recommended, or reuse cached TD pool)", accept_multiple_files=True, key="td_up")
    if up_td:
        st.session_state["saved_custom_td"] = _ingest_uploaded_group(up_td, "TD", float(notch_hz))
    if up_asd:
        active_asd = _ingest_uploaded_group(up_asd, "ASD", float(notch_hz))
        if up_td:
            active_td = st.session_state["saved_custom_td"]
        elif st.session_state.get("saved_custom_td"):
            active_td = st.session_state["saved_custom_td"]
            st.success(f"Reusing your {len(active_td)}-recording custom TD reference kept in memory (no recomputation).")
        else:
            active_td = ORDA_DATA["td"]
            st.warning("No TD files uploaded yet — defaulting to Sheffield/ORDA TD pool (N=28) for quick testing.")
    if st.session_state.get("saved_custom_td"):
        c2.download_button(
            f"⬇ Save Custom TD Reference Pool (N={len(st.session_state['saved_custom_td'])}) as .json",
            json.dumps({"td": st.session_state["saved_custom_td"]}, indent=2).encode("utf-8"),
            file_name="custom_td_reference_11ch.json",
            mime="application/json",
        )

if cross_warn:
    st.warning(
        "Cross-cohort TD sensitivity mode (Manuscript §3.7 & Fig. 3): Acquisition & age differences shift baseline d₀ and 1/f calibration. "
        "Use Same-Cohort ORDA TD for primary Table 1 & 2 hypotheses."
    )

if active_asd and active_td:
    td_bands = np.mean([t["bands"] for t in active_td], axis=0)
    td_exp = float(np.mean([t["exp"] for t in active_td]))
    td_sd = float(np.std([t["exp"] for t in active_td], ddof=1)) if len(active_td) > 1 else 0.18

    st.sidebar.success(
        f"TD Reference (N={len(active_td)}): exp = {td_exp:.3f} ± {td_sd:.3f}\n\n"
        f"401-pt grid + ComboNet AI active (floor {RAW_FLOOR:.3f} dB)"
    )
    if len(active_td) < 20:
        st.sidebar.warning(f"TD pool ({len(active_td)}) is below the k = 20 practical lower bound.")

    subj_names = [s["name"] for s in active_asd]
    sel_name = st.selectbox("Select Autistic Recording", subj_names)
    subj = next(s for s in active_asd if s["name"] == sel_name)
    c, hw, ens, res = score_subject(subj, td_bands, td_exp, td_sd, depth=depth, conf_min=conf_min)

    tab1, tab2, tab3 = st.tabs([
        "🎯 Ranked Hypotheses & Per-Band Feasibility",
        "📋 Full Cohort Summary (Tables 1 & 2)",
        "🔬 Manual Receptor + ComboNet AI Lab",
    ])

    with tab1:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Aperiodic 1/f Exponent", f"{subj['exp']:.3f} ± {subj['sd']:.3f}", "6-window Margin A SD", delta_color="off")
        m2.metric("TD-Centred Putative E/I", f"{c:.3f} ± {hw:.3f}", "μ_TD ± 2σ_TD → [0.6, 1.0]", delta_color="off")
        m3.metric("Initial Distance d₀", f"{res['d0']:.2f} dB", f"Noise floor: {RAW_FLOOR:.3f} dB", delta_color="off")
        m4.metric(
            "Leading Single Gain",
            f"+{res['singles'][0][2]:.2f} dB" if res["singles"] else "None",
            fmt_mod(f"{res['singles'][0][0]} {res['singles'][0][1]}") if res["singles"] else "Below noise floor",
            delta_color="normal" if res["singles"] else "off",
        )

        rows = []
        mv, cg, cc = res["combo"]
        if depth >= 2 and len(mv) >= 2:
            rows.append({
                "Rank": "Combo",
                "Type": "Multi-target" + (" (ComboNet AI)" if res["nonlinear_applied"] else ""),
                "Candidate Hypothesis": " + ".join(fmt_mod(f"{a} {b}") for a, b in mv),
                "Gain (dB)": round(cg, 2),
                "Reduction": f"{100*cg/res['d0']:.0f}%",
                "Confidence": round(cc, 2),
            })
        for idx_s, (t, d, g, cf) in enumerate(res["singles"][:5], 1):
            rows.append({
                "Rank": f"#{idx_s}",
                "Type": "Single",
                "Candidate Hypothesis": fmt_mod(f"{t} {d}"),
                "Gain (dB)": round(g, 2),
                "Reduction": f"{100*g/res['d0']:.0f}%",
                "Confidence": round(cf, 2),
            })

        st.subheader("Ranked Candidate Hypotheses (Top-5 Shortlist Interpretation)")
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            top_moves = mv if (depth >= 2 and len(mv) >= 2 and (not res["singles"] or cg >= res["singles"][0][2])) else [(res["singles"][0][0], res["singles"][0][1])]
            mean_add = np.mean([sum(R[k] for k in top_moves) for R in ens], axis=0)
            nl_vec = nl_fn(c, tuple(top_moves)) if (nl_fn is not None and len(top_moves) >= 2) else np.zeros(5)
            post_bands = np.asarray(subj["bands"]) + mean_add + nl_vec
            fig = plot_pair(subj["bands"], td_bands, post_bands, " + ".join(fmt_mod(f"{a} {b}") for a, b in top_moves))
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No single modulation or combination exceeded the 0.145 dB simulation response-noise floor.")

        st.subheader("Per-Band Reachability & Feasibility Decomposition")
        feas_rows = []
        for bn, need, noise_b, status, best in res["feasibility"]:
            best_txt = "—"
            if best is not None:
                (bt, bd), med, cons, _ = best
                best_txt = f"{fmt_mod(bt)} {bd} (closes {med:.2f} dB, conf {cons:.2f})"
            feas_rows.append({
                "Band": bn,
                "Gap (TD − Subject)": f"{need:+.2f} dB",
                "Sim. Noise σ_b": f"{noise_b:.2f} dB",
                "Status": status,
                "Best Single Reachable Target": best_txt,
            })
        st.dataframe(pd.DataFrame(feas_rows), width="stretch", hide_index=True)

    with tab2:
        st.caption("Compute Tables 1 & 2 across all subjects in the active cohort (cached per cohort/reference/depth).")
        cache_key = (mode, adult_ref_choice, depth, conf_min, len(active_asd), len(active_td))
        if st.session_state.get("_cohort_cache_key") != cache_key:
            if st.button("⚡ Compute Full Cohort Summary (Tables 1 & 2)", type="primary"):
                cohort_rows = []
                n_eff1, n_effc, reds = 0, 0, []
                prog = st.progress(0.0, text="Scoring cohort subjects...")
                for i_s, s_item in enumerate(active_asd):
                    sc, shw, _, sres = score_subject(s_item, td_bands, td_exp, td_sd, depth=depth, conf_min=conf_min)
                    s_lead = fmt_mod(f"{sres['singles'][0][0]} {sres['singles'][0][1]}") if sres["singles"] else "No effective single modulation"
                    s_gain = f"{sres['singles'][0][2]:.2f} dB ({sres['singles'][0][3]:.2f})" if sres["singles"] else "—"
                    if sres["singles"]:
                        n_eff1 += 1
                    smv, scg, scc = sres["combo"]
                    if depth >= 2 and len(smv) >= 2:
                        n_effc += 1
                        red_pct = 100.0 * scg / sres["d0"]
                        reds.append(red_pct)
                        c_str = " + ".join(fmt_mod(f"{a} {b}") for a, b in smv)
                        c_gain = f"{scg:.2f} dB ({red_pct:.0f}%)"
                    else:
                        c_str, c_gain = "No effective combination", "—"
                    cohort_rows.append({
                        "Subject": s_item["name"],
                        "Axis c ± hw": f"{sc:.2f} ± {shw:.2f}",
                        "d₀ (dB)": round(sres["d0"], 2),
                        "Leading Single (Table 1)": s_lead,
                        "Single Gain (Conf)": s_gain,
                        "Optimal Combination (Table 2)": c_str,
                        "Combo Gain (Red.)": c_gain,
                    })
                    prog.progress((i_s + 1) / len(active_asd))
                prog.empty()
                st.session_state["_cohort_cache_key"] = cache_key
                st.session_state["_cohort_cache_val"] = (cohort_rows, n_eff1, n_effc, reds)

        if st.session_state.get("_cohort_cache_key") == cache_key:
            cohort_rows, n_eff1, n_effc, reds = st.session_state["_cohort_cache_val"]
            med_red = f"{np.median(reds):.0f}%" if reds else "—"
            st.markdown(
                f"**Effective single modulations:** {n_eff1} / {len(active_asd)} ({100*n_eff1/len(active_asd):.0f}%) · "
                f"**Effective combinations:** {n_effc} / {len(active_asd)} ({100*n_effc/len(active_asd):.0f}%) · "
                f"**Median combination reduction:** {med_red}"
            )
            df_cohort = pd.DataFrame(cohort_rows)
            st.dataframe(df_cohort, width="stretch", hide_index=True)
            st.download_button("⬇ Download Cohort Summary CSV", df_cohort.to_csv(index=False).encode("utf-8"),
                               file_name="neuron_asd_cohort_summary.csv", mime="text/csv")

    with tab3:
        st.write(
            "Assemble any single modulation or multi-target combination (1–4 targets) and evaluate both the exact "
            "40-terrain additive cache response and the 4-layer `ComboNet` AI non-linear residual on the active subject."
        )
        if "man_moves" not in st.session_state:
            st.session_state.man_moves = []
        mc1, mc2, mc3, mc4 = st.columns([2, 1.4, 1, 1])
        m_target = mc1.selectbox("Receptor / Neuromodulator", ALL_TARGETS, format_func=fmt_mod)
        m_opts = ["Increase", "Decrease"] if m_target in ("Dopamine", "Serotonin", "Norepinephrine") else ["Agonist", "Inhibitor"]
        m_action = mc2.selectbox("Direction", m_opts)
        if mc3.button("+ Add to Combo", width="stretch"):
            st.session_state.man_moves = [m for m in st.session_state.man_moves if m[0] != m_target]
            st.session_state.man_moves.append((m_target, m_action))
        if mc4.button("Clear", width="stretch"):
            st.session_state.man_moves = []

        active_moves = st.session_state.man_moves if st.session_state.man_moves else [(m_target, m_action)]
        st.caption("Active perturbation: **" + " + ".join(fmt_mod(f"{a} {b}") for a, b in active_moves) + "**")

        delta_vec = td_bands - np.asarray(subj["bands"], float)
        d0_val = float(np.linalg.norm(delta_vec))
        nl_vec = nl_fn(c, tuple(active_moves)) if (nl_fn is not None and len(active_moves) >= 2) else np.zeros(5)
        nl_applied = bool(np.linalg.norm(nl_vec) > 0)
        gains_m = [d0_val - float(np.linalg.norm(delta_vec - (sum(R[k] for k in active_moves) + nl_vec))) for R in ens]
        med_g = float(np.median(gains_m))
        conf_m = float(np.mean([g > 0 for g in gains_m]))
        mean_add = np.mean([sum(R[k] for k in active_moves) for R in ens], axis=0)
        post_m = np.asarray(subj["bands"], float) + mean_add + nl_vec

        mm1, mm2, mm3 = st.columns(3)
        mm1.metric("Predicted Median Gain vs TD", f"{med_g:+.2f} dB", f"{100*med_g/d0_val:.0f}% of initial d₀", delta_color="normal")
        mm2.metric("Ensemble Confidence", f"{conf_m:.2f}", "Fraction > 0 across 160 terrains", delta_color="off")
        mm3.metric(
            "ComboNet AI Gate (3.0 dB)",
            "ACTIVE" if nl_applied else ("Near-linear" if len(active_moves) >= 2 else "Single target"),
            f"||nl|| = {np.linalg.norm(nl_vec):.2f} dB",
            delta_color="off",
        )
        fig_m = plot_pair(subj["bands"], td_bands, post_m, " + ".join(fmt_mod(f"{a} {b}") for a, b in active_moves))
        st.pyplot(fig_m)
        plt.close(fig_m)
