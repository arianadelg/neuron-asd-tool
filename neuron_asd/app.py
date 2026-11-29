# -*- coding: utf-8 -*-
"""
Neuron ASD - friendly user interface layer (v1.0, unified revision release).

Wraps `engine.py` and `explorer_core.py` in a tidy, reproducible API:
  * 120 s common window (minimum recommended duration for eyes-closed resting EEG),
  * harmonized central ROI (channels of the 13-electrode vertex cluster present in >=85% of files),
  * native reference (primary),
  * TD-centred putative E/I axis calibration (TD mean +/- 2 SD -> [0.6, 1.0], flatter -> 0.6,
    Margin A converted to axis units),
  * ranked single modulations + non-linear AI-corrected greedy combinations gated by the engine's
    measured response-noise floor (~0.145 dB), plus per-band feasibility.

Outputs are model-based, hypothesis-generating predictions relative to a TD reference — NOT
validated clinical prescriptions.
"""

from __future__ import annotations
import os, io, sys, glob, time, zipfile, tempfile, contextlib, warnings, logging
from dataclasses import dataclass, field
from typing import Optional

def _quiet_environment() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("MNE_USE_NUMBA", "false")
    warnings.filterwarnings("ignore")
    for noisy in ("mne", "tensorflow", "absl", "matplotlib", "fooof", "h5py"):
        try:
            logging.getLogger(noisy).setLevel(logging.ERROR)
        except Exception:
            pass
    try:
        import mne
        mne.set_log_level("ERROR")
    except Exception:
        pass
    try:
        from absl import logging as absl_logging
        absl_logging.set_verbosity(absl_logging.ERROR)
    except Exception:
        pass

_quiet_environment()


@contextlib.contextmanager
def _suppress_output():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        devnull = io.StringIO()
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


with _suppress_output():
    try:
        from . import engine as N
        from . import explorer_core as EC
    except ImportError:
        import engine as N              # type: ignore
        import explorer_core as EC      # type: ignore

import numpy as np

BANDS = list(N.BANDS.keys())
FS = N.FS

# Published pipeline defaults (Section 2.4 of the paper).
WINDOW_SECONDS = 120.0
ROI_PRESENCE_FRAC = 0.85
MIN_ROI_CHANNELS = 3
CENTRAL_ROI = ['Cz', 'C1', 'C2', 'C3', 'C4', 'FCz', 'CPz', 'Fz', 'Pz', 'FC1', 'FC2', 'CP1', 'CP2']
HARMONIZED_ROI_11 = ['C1', 'C2', 'C3', 'C4', 'CPz', 'Fz', 'Pz', 'FC1', 'FC2', 'CP1', 'CP2']


def _biosemi_rename_map():
    try:
        import mne
        names = mne.channels.make_standard_montage('biosemi64').ch_names
        raw = [f'A{i}' for i in range(1, 33)] + [f'B{i}' for i in range(1, 33)]
        return dict(zip(raw, names))
    except Exception:
        return {}

_BIOSEMI_MAP = _biosemi_rename_map()

_READABLE_EXT = ('.set', '.edf', '.bdf', '.gdf', '.vhdr', '.fif', '.fif.gz',
                 '.cnt', '.cdt', '.mff', '.raw', '.nxe')


def _gather_files(source) -> list:
    if isinstance(source, (list, tuple)):
        return sorted(str(s) for s in source)
    source = str(source)
    if source.lower().endswith('.zip'):
        out_dir = tempfile.mkdtemp(prefix="neuron_asd_")
        with zipfile.ZipFile(source) as z:
            z.extractall(out_dir)
        source = out_dir
    if os.path.isdir(source):
        files = []
        for ext in _READABLE_EXT:
            files += glob.glob(os.path.join(source, "**", f"*{ext}"), recursive=True)
        files = [f for f in files if not f.lower().endswith(('.fdt', '.eeg', '.vmrk'))]
        return sorted(set(files))
    if os.path.isfile(source):
        return [source]
    raise FileNotFoundError(f"Could not find EEG data at: {source}")


def _standardize_channels(raw):
    present = set(raw.ch_names)
    mapping = {}
    for old, new in _BIOSEMI_MAP.items():
        if old in present and new not in present and new not in mapping.values():
            mapping[old] = new
    if mapping:
        with _suppress_output():
            raw.rename_channels(mapping)
    canon = {c.lower(): c for c in CENTRAL_ROI}
    case_map = {ch: canon[ch.lower()] for ch in raw.ch_names
                if ch.lower() in canon and ch != canon[ch.lower()]}
    if case_map:
        with _suppress_output():
            raw.rename_channels(case_map)
    return raw


def _load_raw(file_path):
    try:
        with open(os.path.join(os.path.expanduser("~"), ".mne", "mne-python.json"), "r+"):
            pass
    except Exception:
        os.environ.setdefault("_MNE_FAKE_HOME_DIR", tempfile.gettempdir())
    import mne
    readers = {
        '.set': mne.io.read_raw_eeglab, '.edf': mne.io.read_raw_edf,
        '.bdf': mne.io.read_raw_bdf, '.gdf': mne.io.read_raw_gdf,
        '.vhdr': mne.io.read_raw_brainvision, '.fif': mne.io.read_raw_fif,
        '.cnt': mne.io.read_raw_cnt, '.cdt': mne.io.read_raw_curry,
        '.mff': mne.io.read_raw_egi, '.raw': mne.io.read_raw_egi,
        '.nxe': mne.io.read_raw_eximia,
    }
    low = file_path.lower()
    ext = '.fif' if low.endswith('.fif.gz') else os.path.splitext(low)[1]
    with _suppress_output():
        if ext in readers:
            raw = readers[ext](file_path, preload=True, verbose='ERROR')
        elif hasattr(mne.io, 'read_raw'):
            raw = mne.io.read_raw(file_path, preload=True, verbose='ERROR')
        else:
            raw = mne.io.read_raw_edf(file_path, preload=True, verbose='ERROR')
    return _standardize_channels(raw)


def _roi_signal(raw, roi_channels, notch_hz: float = 50.0):
    have = [c for c in roi_channels if c in raw.ch_names]
    if len(have) < MIN_ROI_CHANNELS:
        return None, have
    with _suppress_output():
        raw.pick(have)
        if abs(raw.info['sfreq'] - FS) > 1e-6:
            raw.resample(FS, verbose='ERROR')
        raw.filter(0.5, 80.0, verbose='ERROR')
        try:
            raw.notch_filter(notch_hz, verbose='ERROR')
        except Exception:
            pass
    data = raw.get_data().mean(axis=0)
    n = int(WINDOW_SECONDS * FS)
    if len(data) >= n:
        data = data[:n]
    return data, have


def _features_from_signal(signal):
    """Returns (band_vector, exponent, fit_R2)."""
    with _suppress_output():
        s = np.asarray(signal, float)
        s = (s - s.mean()) / (s.std() + 1e-12)
        spec, f, t = N.spectrogram_db_of_signal(s)
        spec = N.align_level_to_model(spec)
        bands_mean = N.band_power_mean(spec, f, t)
        band_vec = np.array([bands_mean[b] for b in BANDS], float)
        FOOOF = N._lazy_fooof()
        exp, sd, r2 = N._exp_of_signal(s, FOOOF, n_windows=6)
    return band_vec, float(exp), float(r2)


def _features_and_sd(signal, n_windows: int = 6):
    """Returns (band_vector, exponent, fit_R2, margin_a_sd) matching the manuscript pipeline."""
    band_vec, exp, r2 = _features_from_signal(signal)
    w = len(signal) // n_windows
    es = []
    for i in range(n_windows):
        seg = signal[i * w:(i + 1) * w]
        if len(seg) >= FS * 2:
            try:
                es.append(_features_from_signal(seg)[1])
            except Exception:
                pass
    sd = float(np.std(es)) if len(es) >= 2 else 0.05
    return np.asarray(band_vec, float), float(exp), float(r2), sd


def _common_roi(files):
    counts = {c: 0 for c in CENTRAL_ROI}
    n_ok = 0
    for fp in files:
        try:
            raw = _load_raw(fp)
        except Exception:
            continue
        n_ok += 1
        present = set(raw.ch_names)
        for c in CENTRAL_ROI:
            if c in present:
                counts[c] += 1
    if n_ok == 0:
        return [], counts
    keep = [c for c in CENTRAL_ROI if counts[c] >= ROI_PRESENCE_FRAC * n_ok]
    return keep, counts


# ----------------------------------------------------------------------------------
# Public data classes
# ----------------------------------------------------------------------------------
@dataclass
class Reference:
    """A typically-developing (TD) reference built from real (same-cohort, age-matched) recordings."""
    n: int
    exponent: float
    exponent_sd: float
    bands: np.ndarray
    roi: list
    per_file_exponents: list = field(default_factory=list)

    def reliability_note(self) -> str:
        if self.n >= 20:
            return ("Reference meets the practical lower bound (>=20 same-cohort, age-matched recordings): "
                    "internal E/I class consistency ~87-89%.")
        if self.n >= 12:
            return "Reference usable but imprecise (12-19 recordings): expect ~81-86% class self-consistency."
        if self.n >= 3:
            return "Small reference (3-11 recordings): up to ~1/3 of subjects may be reclassified. Supply >=20."
        return "Reference too small (<3 recordings): not recommended."


@dataclass
class SubjectResult:
    """Per-subject output: putative E/I placement and ranked modulations relative to TD."""
    name: str
    exponent: float
    margin_a_sd: float
    fit_r2: float
    ei_class: str
    ei_axis_center: float
    ei_axis_halfwidth: float
    top_target: str
    top_direction: str
    confidence: float
    distance_before: float
    distance_after: float
    gain_db: float
    gain_pct: float
    optimal_combination: list
    combo_gain_db: float
    combo_confidence: float
    combo_reduction_pct: float
    band_deviation: dict
    feasibility: list
    all_recommendations: list


# ----------------------------------------------------------------------------------
# Cached response bank + ComboNet
# ----------------------------------------------------------------------------------
_BANK_MEM = {}
_COMBO_NET = None
_COMBO_NL_FN = None

REALISTIC_BETA_DEFAULT = 1.7


def enable_realistic_mode(beta: float = REALISTIC_BETA_DEFAULT, verbose: bool = True) -> None:
    N.NeuralMass.DRIVE_EXPONENT = float(beta)
    if verbose:
        print(f"Realistic mode ON (tissue filter, beta={beta}).")


def disable_realistic_mode(verbose: bool = True) -> None:
    N.NeuralMass.DRIVE_EXPONENT = None
    if verbose:
        print("Realistic mode OFF. Simulator restored to default behaviour.")


def _cache_dir() -> str:
    for base in (os.environ.get("NEURON_ASD_CACHE"), os.path.expanduser("~"), tempfile.gettempdir()):
        if not base:
            continue
        d = base if base == os.environ.get("NEURON_ASD_CACHE") else os.path.join(base, ".neuron_asd_cache")
        try:
            os.makedirs(d, exist_ok=True)
            test_f = os.path.join(d, ".write_test")
            with open(test_f, "w") as fh:
                fh.write("ok")
            os.remove(test_f)
            return d
        except Exception:
            continue
    return tempfile.gettempdir()


def prepare(step: float = 0.005, verbose: bool = True, use_cache: bool = True):
    """Enable numba, load ComboNet, measure response-noise floor, and build/load the response bank."""
    global _COMBO_NET, _COMBO_NL_FN
    EC.enable_fast_engine(N, verbose=False)
    if _COMBO_NET is None:
        _COMBO_NET, _ = EC.load_combo_net()
        _COMBO_NL_FN = EC.make_nonlinear_fn(N, _COMBO_NET)

    beta = getattr(N.NeuralMass, "DRIVE_EXPONENT", None)
    key = f"bank_v1_{beta}_{step:.4f}"
    if key in _BANK_MEM:
        return _BANK_MEM[key]

    sigma_b, raw_floor = EC.measure_floor(N, EC.terrain_at, list(N.RESP_SEEDS[:4]), 8)
    grid = np.round(np.arange(0.6, 1.0 + 1e-9, step), 4)
    cpath = os.path.join(_cache_dir(), f"{key}.npz")
    if use_cache and os.path.exists(cpath):
        try:
            z = np.load(cpath)
            keys = [tuple(k.split("|")) for k in z["keys"]]
            R = z["R"]
            out = (grid, R, keys, sigma_b, raw_floor)
            _BANK_MEM[key] = out
            if verbose:
                print(f"Response cache loaded ({len(grid)} E/I points, floor={raw_floor:.3f} dB).")
            return out
        except Exception:
            pass

    if verbose:
        print(f"Building response cache on {len(grid)} E/I points (first run only)...")
    seeds = list(N.RESP_SEEDS[:4]); n_runs = 8
    Z = np.zeros(len(N.MOD_ORDER)); moves = N._modulation_moves()
    R = np.zeros((len(grid), len(seeds), len(moves), len(BANDS)))
    for i, ei in enumerate(grid):
        bl = EC.terrain_at(float(ei))
        for j, sd in enumerate(seeds):
            base = N._bands_vec(bl, Z, sd, n_runs)
            for m_i, (nm, dr, sg, vec) in enumerate(moves):
                R[i, j, m_i] = N._bands_vec(bl, vec, sd, n_runs) - base
    keys = [(nm, dr) for (nm, dr, sg, vec) in moves]
    if use_cache:
        try:
            np.savez_compressed(cpath, grid=grid, R=R, keys=np.array([f"{a}|{b}" for (a, b) in keys]))
        except Exception:
            pass
    out = (grid, R, keys, sigma_b, raw_floor)
    _BANK_MEM[key] = out
    if verbose:
        print(f"Response cache ready (floor={raw_floor:.3f} dB).")
    return out


def load_example_data(n_asd: int = 5, n_td: int = 20, duration_sec: float = 120.0):
    """Generate deterministic bundled 120-s example signals on a realistic 1/f scale (beta=1.7)
    for instant one-click evaluation without downloading or uploading external files.
    Returns (asd_signals_dict, td_signals_dict)."""
    EC.enable_fast_engine(N, verbose=False)
    prev = N.NeuralMass.DRIVE_EXPONENT
    try:
        N.NeuralMass.DRIVE_EXPONENT = REALISTIC_BETA_DEFAULT
        td_profiles = [
            dict(g_nmda_ei=1.00 + 0.05 * np.sin(i), g_nmda_ee=1.00 + 0.03 * np.cos(i), low_freq_amp=0.02)
            for i in range(n_td)
        ]
        td_sigs = {
            f"exampleTD{i+1:02d}": N.NeuralMass(**td_profiles[i]).simulate_single(duration_sec=duration_sec, seed=500 + 13 * i)
            for i in range(n_td)
        }
        asd_profiles = [
            dict(g_nmda_ei=0.65, g_nmda_ee=0.82, low_freq_amp=0.16),
            dict(g_nmda_ei=0.75, g_nmda_ee=0.78, low_freq_amp=0.08),
            dict(g_nmda_ei=0.98, g_nmda_ee=1.01, low_freq_amp=0.02),
            dict(g_nmda_ei=1.12, g_nmda_ee=0.92, low_freq_amp=0.12),
            dict(g_nmda_ei=0.62, g_nmda_ee=0.88, low_freq_amp=0.04),
        ]
        asd_sigs = {
            f"exampleASD{i+1}": N.NeuralMass(**asd_profiles[i % len(asd_profiles)]).simulate_single(
                duration_sec=duration_sec, seed=900 + 29 * i
            )
            for i in range(n_asd)
        }
        return asd_sigs, td_sigs
    finally:
        N.NeuralMass.DRIVE_EXPONENT = prev


def build_reference(td_source, roi=None, also_harmonize_with=None) -> Reference:
    """Build a TD reference from a folder, .zip, list of EEG files, or dict of signals."""
    if isinstance(td_source, dict):
        exps, band_list = [], []
        for sig in td_source.values():
            b, e, _ = _features_from_signal(sig)
            exps.append(e); band_list.append(b)
        sd = float(np.std(exps, ddof=1)) if len(exps) >= 2 else 0.18
        return Reference(n=len(exps), exponent=float(np.mean(exps)), exponent_sd=sd,
                         bands=np.mean(np.vstack(band_list), axis=0), roi=list(roi or HARMONIZED_ROI_11),
                         per_file_exponents=[float(e) for e in exps])

    files = _gather_files(td_source)
    if not files:
        raise FileNotFoundError("No EEG files found for the TD reference.")
    if roi is None:
        pool_for_roi = list(files) + (_gather_files(also_harmonize_with) if also_harmonize_with else [])
        roi, _ = _common_roi(pool_for_roi)
        if len(roi) < MIN_ROI_CHANNELS:
            roi = list(HARMONIZED_ROI_11)
    exps, band_list = [], []
    for fp in files:
        try:
            raw = _load_raw(fp)
            sig, have = _roi_signal(raw, roi)
            if sig is None:
                continue
            bands, exp, r2 = _features_from_signal(sig)
            exps.append(exp); band_list.append(bands)
        except Exception:
            continue
    if not exps:
        raise RuntimeError("None of the TD files could be processed. Check the ROI and formats.")
    sd = float(np.std(exps, ddof=1)) if len(exps) >= 2 else 0.18
    return Reference(n=len(exps), exponent=float(np.mean(exps)), exponent_sd=sd,
                     bands=np.mean(np.vstack(band_list), axis=0), roi=list(roi),
                     per_file_exponents=[float(e) for e in exps])


def analyze_subject(subject_source, reference: Reference, subject_name=None,
                    exact: bool = False, n_terrains: int = 40) -> SubjectResult:
    """Analyze one subject (EEG file path or 1D signal array) relative to a TD reference."""
    grid, R, keys, sigma_b, raw_floor = prepare(verbose=False)
    if isinstance(subject_source, np.ndarray):
        sig = subject_source
        name = subject_name or "subject"
    else:
        name = subject_name or os.path.splitext(os.path.basename(str(subject_source)))[0]
        raw = _load_raw(str(subject_source))
        sig, have = _roi_signal(raw, reference.roi)
        if sig is None:
            raise RuntimeError(f"{name}: fewer than {MIN_ROI_CHANNELS} reference-ROI channels available.")

    bands, exp, r2, m_sd = _features_and_sd(sig)
    d = exp - reference.exponent
    noise = getattr(N, "EI_NOISE", 0.05)
    ei_cls = ("higher putative E/I (flatter)" if d < -noise else
              "lower putative E/I (steeper)" if d > noise else "within TD range")

    ei_c, hw = EC.place_td_centred(exp, m_sd, reference.exponent, reference.exponent_sd)
    lo, hi = max(0.6, ei_c - hw), min(1.0, ei_c + hw)
    if hi - lo < 1e-6:
        hi = min(1.0, lo + 0.02)

    if exact:
        seeds = list(N.RESP_SEEDS[:4]); Z = np.zeros(len(N.MOD_ORDER)); moves = N._modulation_moves()
        ens = []
        for ei_pt in np.linspace(lo, hi, n_terrains):
            bl = EC.terrain_at(float(ei_pt))
            for sd_i in seeds:
                base = N._bands_vec(bl, Z, sd_i, 8)
                ens.append({(nm, dr): N._bands_vec(bl, vec, sd_i, 8) - base for (nm, dr, sg, vec) in moves})
    else:
        step = float(grid[1] - grid[0])
        idx = np.clip(np.round((np.linspace(lo, hi, n_terrains) - 0.6) / step).astype(int), 0, len(grid) - 1)
        ens = [{key: R[i, j, m_i] for m_i, key in enumerate(keys)} for i in idx for j in range(R.shape[1])]

    res = EC.recommend(
        N, bands, reference.bands, ens,
        sigma_b=sigma_b, raw_floor=raw_floor,
        floor_mult=1.0, conf_min=0.0, band_sigma=2.0, greedy_k=4,
        ei_center=ei_c, nonlinear_fn=_COMBO_NL_FN,
    )
    d0 = float(res["d0"])
    singles = res["singles"]
    moves_c, cg, cc = res["combo"]
    if singles:
        top_t, top_d, g_db, conf = singles[0]
    else:
        top_t, top_d, g_db, conf = "(none)", "", 0.0, 0.0
    after = max(0.0, d0 - g_db)
    has_combo = len(moves_c) >= 2
    dev = {b: float(reference.bands[i] - bands[i]) for i, b in enumerate(BANDS)}

    return SubjectResult(
        name=name, exponent=exp, margin_a_sd=m_sd, fit_r2=r2, ei_class=ei_cls,
        ei_axis_center=ei_c, ei_axis_halfwidth=hw,
        top_target=top_t, top_direction=top_d, confidence=float(conf),
        distance_before=d0, distance_after=after,
        gain_db=float(g_db), gain_pct=float(100.0 * g_db / d0) if d0 > 0 else 0.0,
        optimal_combination=list(moves_c) if has_combo else [],
        combo_gain_db=float(cg) if has_combo else 0.0,
        combo_confidence=float(cc) if has_combo else 0.0,
        combo_reduction_pct=float(100.0 * cg / d0) if (has_combo and d0 > 0) else 0.0,
        band_deviation=dev, feasibility=res["feasibility"],
        all_recommendations=[(t, dr, float(g), float(c)) for (t, dr, g, c) in singles[:5]],
    )


def analyze_folder(asd_source, reference: Reference, exact: bool = False):
    """Analyze every recording in a folder/zip/list/dict relative to the TD reference."""
    import pandas as pd
    prepare(verbose=False)
    items = list(asd_source.items()) if isinstance(asd_source, dict) else [(None, fp) for fp in _gather_files(asd_source)]
    rows = []
    for nm, src in items:
        try:
            r = analyze_subject(src, reference, subject_name=nm, exact=exact)
            combo_str = " + ".join(f"{a} {b}" for a, b in r.optimal_combination) if r.optimal_combination else "No effective combination"
            rows.append(dict(
                subject=r.name, exponent=round(r.exponent, 3), margin_A_SD=round(r.margin_a_sd, 3),
                fit_R2=round(r.fit_r2, 3), putative_EI_class=r.ei_class,
                leading_single=(f"{r.top_target} {r.top_direction}" if r.top_target != "(none)" else "No effective single modulation"),
                single_gain_dB=round(r.gain_db, 2) if r.top_target != "(none)" else None,
                single_confidence=round(r.confidence, 2) if r.top_target != "(none)" else None,
                optimal_combination=combo_str,
                combo_gain_dB=round(r.combo_gain_db, 2) if r.optimal_combination else None,
                combo_reduction_pct=round(r.combo_reduction_pct, 0) if r.optimal_combination else None,
                distance_before_dB=round(r.distance_before, 2),
                distance_after_single_dB=round(r.distance_after, 2),
            ))
        except Exception as e:
            label = nm or os.path.basename(str(src))
            rows.append(dict(subject=label, putative_EI_class=f"skipped ({e})"))
    return pd.DataFrame(rows)


def show(result: SubjectResult) -> None:
    print(f"Subject: {result.name}  (hypothesis-generating output, NOT clinical prescription)")
    print(f"  Aperiodic exponent    : {result.exponent:.3f} +/- {result.margin_a_sd:.3f} (Margin A)  [fit R^2 = {result.fit_r2:.3f}]")
    print(f"  Putative E/I placement: {result.ei_class}  (axis {result.ei_axis_center:.3f} +/- {result.ei_axis_halfwidth:.3f})")
    if result.top_target == "(none)":
        print("  Leading single        : No effective single modulation cleared the response-noise floor.")
    else:
        print(f"  Leading single        : {result.top_target} {result.top_direction}  "
              f"(+{result.gain_db:.2f} dB, confidence {result.confidence:.2f})")
        print(f"  Distance to TD ref    : {result.distance_before:.2f} dB -> {result.distance_after:.2f} dB")
    if result.optimal_combination:
        ctxt = " + ".join(f"{a} {b}" for a, b in result.optimal_combination)
        print(f"  Optimal combination   : {ctxt}  (+{result.combo_gain_db:.2f} dB, {result.combo_reduction_pct:.0f}% reduction)")
    _plot_subject(result)


def _plot_subject(result: SubjectResult):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw={'width_ratios': [1, 1.3]})
    a1.barh([0], [result.distance_before], color="#B03A2E", height=.5, label="before")
    a1.barh([0], [result.distance_after], color="#1E7B47", height=.5, label="after (predicted)")
    a1.set_yticks([]); a1.set_xlabel("distance to TD reference (dB)")
    a1.set_title("Predicted shift relative to TD"); a1.legend(fontsize=8, loc="lower right")
    bands = list(result.band_deviation.keys())
    vals = [result.band_deviation[b] for b in bands]
    cols = ["#1F4E79" if v >= 0 else "#C77F0A" for v in vals]
    a2.bar(bands, vals, color=cols)
    a2.axhline(0, color="#888", lw=.8)
    a2.set_ylabel("TD - subject (dB)"); a2.set_title("Spectral gap relative to TD")
    plt.tight_layout(); plt.show()


def reference_summary(reference: Reference) -> None:
    print(f"TD reference built from {reference.n} recording(s).")
    print(f"  Mean aperiodic exponent : {reference.exponent:.3f} (SD {reference.exponent_sd:.3f})")
    print(f"  Harmonized ROI channels : {', '.join(reference.roi)}")
    print(f"  Reliability             : {reference.reliability_note()}")


__all__ = ["Reference", "SubjectResult", "prepare", "enable_realistic_mode",
           "disable_realistic_mode", "load_example_data", "build_reference",
           "analyze_subject", "analyze_folder", "show", "reference_summary",
           "BANDS", "FS", "CENTRAL_ROI", "HARMONIZED_ROI_11"]
