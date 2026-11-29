# -*- coding: utf-8 -*-
"""
Neuron ASD Explorer — recommendation core (v1.0, unified revision release)
==========================================================================

Importable core shared by `neuron_asd.app`, `Neuron_ASD_Explorer.ipynb`, and `neuron_asd_tables.py`:

  * enable_fast_engine()  — numba JIT integrator by default, verified against the reference NumPy engine.
  * measure_floor()       — seed-to-seed response-noise floor measured from the engine (per band & global).
  * place_td_centred()    — TD-centred putative E/I axis calibration (TD mean +/- 2 SD -> [0.6, 1.0],
                            flatter exponent -> 0.6) with Margin A converted to axis units.
  * load_combo_net()      — pure-NumPy reader for `combo_ai_general.keras` (works with or without TensorFlow).
  * recommend()           — raw-dB ranked single modulations + non-linear AI-corrected greedy combinations,
                            both gated by the unified measured floor, plus per-band feasibility read-out.
"""
from __future__ import annotations
import io
import os
import json
import math
import types
import zipfile
import numpy as np

# ------------------------------------------------------------------ config defaults
FLOOR_MULT   = 1.0     # gate = FLOOR_MULT * measured 1-sigma response noise (raw dB)
CONF_MIN     = 0.0     # ranking is by gain; confidence is reported alongside, not used as a hard gate
BAND_SIGMA   = 2.0     # a band is 'reachable' if some target closes >= BAND_SIGMA * (band noise) of its gap
SELFTEST_TOL = 1e-9    # numba vs reference engine tolerance on band-power dB (measured ~1e-14)

_FLOOR_CACHE: dict = {}     # keyed by engine signature -> (sigma_b, raw_floor)
_FAST_ON = False


# ================================================================== (1) fast engine
def enable_fast_engine(N, n_runs_selftest: int = 8, tol: float = SELFTEST_TOL, verbose: bool = True) -> bool:
    """Monkey-patch NeuralMass.simulate_single with a numba build, verified against the reference engine."""
    global _FAST_ON
    if _FAST_ON:
        return True
    try:
        from numba import njit
    except Exception:
        if verbose:
            print("[explorer_core] numba not installed (pip install numba); using reference engine.")
        return False

    @njit(fastmath=False)
    def _core(steps, dt, sq, sigma, f_slow, lfa, p0, wee_gee, wi1e, wi2e, wei1, wei2, te, ti1, ti2, xi):
        E = 0.1; I1 = 0.0; I2 = 0.0
        eeg = np.empty(steps); ssg = sq * sigma; tpf = 2.0 * math.pi * f_slow
        for i in range(steps):
            eeg[i] = E
            p = p0 + lfa * math.sin(tpf * (i * dt))
            sE = 1.0 / (1.0 + math.exp(-(E - 2.5)))
            sI1 = 1.0 / (1.0 + math.exp(-(I1 - 2.5)))
            sI2 = 1.0 / (1.0 + math.exp(-(I2 - 2.5)))
            I_E = wee_gee * sE + wi1e * sI1 + wi2e * sI2 + p
            dE = (-E + I_E) / te; dI1 = (-I1 + wei1 * sE) / ti1; dI2 = (-I2 + wei2 * sE) / ti2
            E = (E + dt * dE) + ssg * xi[i, 0]
            I1 = (I1 + dt * dI1) + ssg * xi[i, 1]
            I2 = (I2 + dt * dI2) + ssg * xi[i, 2]
        return eeg

    def simulate_numba(self, duration_sec=None, seed=None):
        dur = duration_sec if duration_sec is not None else _DURATION[0]
        rng = np.random.default_rng(seed); steps = int(dur * self.fs)
        xi = rng.standard_normal((steps, 3))
        eeg = _core(steps, self.dt, math.sqrt(self.dt), self.sigma, self.f_slow, self.low_freq_amp,
                    self.p_base, self.w_ee * self.g_nmda_ee, self.w_i1e, self.w_i2e, self.w_ei1, self.w_ei2,
                    self.tau_e, self.tau_i1, self.tau_i2, xi)
        if self.DRIVE_EXPONENT:
            eeg = self._tissue_filter(eeg)
        return eeg

    _DURATION = [N.DURATION]
    max_db = 0.0
    for params in (N.ASD_PARAMS, N.TD_PARAMS):
        m = N.NeuralMass(**params); sa, f, t = m.averaged_spectrogram_db(seed=3, n_runs=n_runs_selftest)
        mf = N.NeuralMass(**params); mf.simulate_single = types.MethodType(simulate_numba, mf)
        sb, f, t = mf.averaged_spectrogram_db(seed=3, n_runs=n_runs_selftest)
        pa = N.band_power_mean(sa, f, t); pb = N.band_power_mean(sb, f, t)
        max_db = max(max_db, max(abs(pa[k] - pb[k]) for k in pa))
    if max_db <= tol:
        N.NeuralMass.simulate_single = simulate_numba
        _FAST_ON = True
        if verbose:
            print(f"[explorer_core] numba enabled (self-test vs reference: {max_db:.2e} dB <= {tol:.0e}).")
        return True
    if verbose:
        print(f"[explorer_core] numba self-test diff {max_db:.2e} dB > tol; keeping reference engine.")
    return False


# ================================================================== (2) axis & terrains
def terrain_at(ei: float) -> dict:
    """Linearly interpolate between the ASD endpoint (0.6) and the TD endpoint (1.0)."""
    fr = (float(ei) - 0.6) / 0.4
    return {
        "g_nmda_ei": float(ei),
        "g_nmda_ee": float(0.8 + fr * 0.2),
        "low_freq_amp": float(0.15 - fr * 0.15),
    }


def place_td_centred(exp: float, margin_a_sd: float, exp_td: float, sd_td: float) -> tuple[float, float]:
    """TD-centred putative E/I axis calibration:
      * TD mean maps to 0.8; TD mean +/- 2 SD spans [0.6, 1.0].
      * Direction fixed by convention: flatter spectrum (lower exponent, higher putative E/I) -> 0.6.
      * Subject's within-recording exponent SD (Margin A) is converted to axis units via the slope."""
    sdt = max(float(sd_td), 1e-6)
    slope = 0.4 / (4.0 * sdt)
    c = float(np.clip(0.8 + slope * (float(exp) - float(exp_td)), 0.6, 1.0))
    hw = max(0.02, slope * float(margin_a_sd))
    return c, hw


# ================================================================== (3) pure-NumPy combination network
class ComboNet:
    """Evaluates `combo_ai_general.keras` (Dense MLP, ReLU/linear) directly in NumPy via h5py,
    avoiding TensorFlow/Keras version incompatibilities while remaining bit-identical."""
    def __init__(self, path: str):
        import h5py
        with zipfile.ZipFile(path, "r") as z:
            cfg = json.loads(z.read("config.json"))["config"]["layers"]
            wbytes = z.read("model.weights.h5")
        with h5py.File(io.BytesIO(wbytes), "r") as f:
            self.layers = []
            for L in cfg:
                if L["class_name"] == "Dense":
                    nm = L["config"]["name"]
                    W = np.asarray(f[f"layers/{nm}/vars/0"][()], dtype=np.float32)
                    b = np.asarray(f[f"layers/{nm}/vars/1"][()], dtype=np.float32)
                    self.layers.append((W, b, L["config"]["activation"]))

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        for W, b, act in self.layers:
            h = h @ W + b
            if act == "relu":
                h = np.maximum(h, 0.0)
            elif act != "linear":
                raise ValueError(f"Unsupported activation: {act}")
        return h


def load_combo_net(path: str | None = None):
    """Load `combo_ai_general.keras` using pure-NumPy ComboNet first, falling back to Keras if needed."""
    cands = []
    if path:
        cands.append(path)
    here = os.path.dirname(os.path.abspath(__file__))
    cands.extend([
        os.path.join(here, "models", "combo_ai_general.keras"),
        os.path.join(os.path.dirname(here), "models", "combo_ai_general.keras"),
        os.path.join(os.getcwd(), "combo_ai_general.keras"),
        os.path.join(os.getcwd(), "models", "combo_ai_general.keras"),
    ])
    env_root = os.environ.get("NEURON_ASD_ROOT", "")
    if env_root:
        cands.append(os.path.join(env_root, "models", "combo_ai_general.keras"))
    resolved = next((p for p in cands if p and os.path.exists(p)), None)
    if resolved is None:
        return None, None
    try:
        return ComboNet(resolved), resolved
    except Exception:
        try:
            import tensorflow as tf
            return tf.keras.models.load_model(resolved), resolved
        except Exception:
            return None, resolved


def make_nonlinear_fn(N, net, thr: float = 3.0):
    """Build the `nonlinear_fn(ei, combo)` callback expected by `recommend()`."""
    if net is None:
        return None
    moves_vec = {(nm, dr): vec for (nm, dr, sg, vec) in N._modulation_moves()}
    n_bands = len(N.BANDS)
    n_mod = len(N.MOD_ORDER)

    def _nl(ei, combo):
        vec = np.zeros(n_mod)
        for key in combo:
            if key in moves_vec:
                vec = vec + moves_vec[key]
        x = np.concatenate([[float(ei)], vec])[None, :].astype("float32")
        res = net.predict(x)[0]
        return res if float(np.linalg.norm(res)) > thr else np.zeros(n_bands)

    return _nl


# ================================================================== (4) measured floor
def _engine_signature(N) -> str:
    return f"{getattr(N.NeuralMass, 'DRIVE_EXPONENT', None)}|{len(N.MOD_ORDER)}"


def measure_floor(N, terrain_fn=terrain_at, seeds=None, n_runs: int = 8,
                  eis=(0.6, 0.7, 0.8, 0.9, 1.0), force: bool = False):
    """Seed-only response-noise SD per band at fixed terrains, averaged over all moves and terrains."""
    key = _engine_signature(N)
    if not force and key in _FLOOR_CACHE:
        return _FLOOR_CACHE[key]
    seeds = list(N.RESP_SEEDS[:4]) if seeds is None else list(seeds)
    Z = np.zeros(len(N.MOD_ORDER)); moves = N._modulation_moves()
    per_band, raw_norm = [], []
    for ei in eis:
        bl = terrain_fn(ei)
        for (nm, dr, s, vec) in moves:
            Rs = np.array([N._bands_vec(bl, vec, sd, n_runs) - N._bands_vec(bl, Z, sd, n_runs) for sd in seeds])
            per_band.append(Rs.std(0))
            raw_norm.append(np.std([np.linalg.norm(r) for r in Rs]))
    sigma_b = np.mean(per_band, 0)
    raw_floor = float(np.mean(raw_norm))
    _FLOOR_CACHE[key] = (sigma_b, raw_floor)
    return sigma_b, raw_floor


# ================================================================== (5) recommender
def _greedy(delta, Rd, k, gate):
    """Greedy: each added move must reduce the residual norm by > gate (raw dB)."""
    resid = np.asarray(delta, float).copy(); chosen = []; used = set()
    for _ in range(k):
        best = None; bn = np.linalg.norm(resid) - gate
        for key, r in Rd.items():
            if key[0] in used:
                continue
            nn = np.linalg.norm(resid - r)
            if nn < bn:
                bn = nn; best = (key, r)
        if best is None:
            break
        chosen.append(best[0]); used.add(best[0][0]); resid = resid - best[1]
    return chosen


def per_band_feasibility(delta, ensemble, bands, sigma_b, band_sigma=BAND_SIGMA, conf_min=CONF_MIN):
    """Overshoot-safe per-band feasibility classification: typical, reachable, or unreachable."""
    allk = set().union(*[set(R.keys()) for R in ensemble]) if ensemble else set()
    rows = []
    for bi, bn in enumerate(bands):
        need = float(delta[bi]); typ = abs(need) < band_sigma * sigma_b[bi]; best = None
        if not typ:
            for key in allk:
                Rb = np.array([R[key][bi] for R in ensemble if key in R])
                if Rb.size == 0:
                    continue
                pbgain = np.abs(need) - np.abs(need - Rb)
                med = float(np.median(pbgain)); cons = float((pbgain > 0).mean())
                if med >= band_sigma * sigma_b[bi] and cons >= conf_min:
                    if best is None or med > best[1]:
                        best = (key, med, cons, float(np.median(Rb)))
        rows.append((bn, need, float(sigma_b[bi]),
                     "typical" if typ else ("reachable" if best else "unreachable"), best))
    return rows


def recommend(N, subj_bands, td_bands, ensemble, *, sigma_b, raw_floor,
              floor_mult=FLOOR_MULT, conf_min=CONF_MIN, band_sigma=BAND_SIGMA, greedy_k=4,
              ei_center=None, nonlinear_fn=None):
    """Raw-dB recommendation with unified measured floor, deterministic tie-break, non-linear AI
    combination correction, and per-band feasibility read-out."""
    bands = list(N.BANDS.keys())
    delta = np.asarray(td_bands, float) - np.asarray(subj_bands, float)
    d0 = float(np.linalg.norm(delta)); gate = floor_mult * raw_floor
    allk = sorted(set().union(*[set(R.keys()) for R in ensemble])) if ensemble else []

    rows = []
    for key in allk:
        g = np.array([d0 - float(np.linalg.norm(delta - R[key])) for R in ensemble if key in R])
        if g.size:
            rows.append((key[0], key[1], float(np.median(g)), float((g > 0).mean())))
    rows.sort(key=lambda r: (-r[2], -r[3], r[0], r[1]))
    singles = [r for r in rows if r[2] >= gate and r[3] >= conf_min]

    def _combo_gain(moves, nlv):
        cg = []
        for R in ensemble:
            resp = np.zeros(len(bands)); ok = True
            for key in moves:
                if key in R:
                    resp = resp + R[key]
                else:
                    ok = False
            if ok:
                cg.append(d0 - float(np.linalg.norm(delta - (resp + nlv))))
        cg = np.array(cg) if cg else np.array([0.0])
        return float(np.median(cg)), float((cg > 0).mean())

    meanR = {key: np.mean([R[key] for R in ensemble if key in R], axis=0) for key in allk}
    zero = np.zeros(len(bands))
    cand = set()
    if rows:
        cand.add(((rows[0][0], rows[0][1]),))
    if allk:
        cand.add(tuple(_greedy(delta, meanR, greedy_k, gate)))
    for R in ensemble:
        cand.add(tuple(_greedy(delta, R, greedy_k, gate)))

    _nl_cache = {}
    def _nl_for(c):
        if len(c) < 2 or nonlinear_fn is None or ei_center is None:
            return zero, False
        if c in _nl_cache:
            return _nl_cache[c]
        v = zero
        try:
            vv = np.asarray(nonlinear_fn(ei_center, tuple(c)), float)
            if vv.shape == (len(bands),):
                v = vv
        except Exception:
            v = zero
        out = (v, bool(np.linalg.norm(v) > 0)); _nl_cache[c] = out; return out

    best = None
    for c in sorted(cand):
        if not c:
            continue
        nlv, applied = _nl_for(c)
        g, cf = _combo_gain(c, nlv)
        if best is None or g > best[1]:
            best = (list(c), g, cf, applied)
    nl_applied = bool(best[3]) if best else False
    if best is not None and best[1] >= gate and best[2] >= conf_min:
        combo = (best[0], best[1], best[2])
    else:
        combo = ([], float(best[1]) if best else 0.0, float(best[2]) if best else 0.0)

    feas = per_band_feasibility(delta, ensemble, bands, sigma_b, band_sigma, conf_min)
    return dict(d0=d0, gate=gate, singles=singles, combo=combo, feasibility=feas,
                nonlinear_applied=nl_applied)
