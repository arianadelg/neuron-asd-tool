"""Per-subject recommendations on ds006780 with the FINAL v2 method of neuron_asd_tables.py
(Margin A, 40 terrains, 4 seeds x 8 runs, measured unified floor, gain ranking, greedy combos
corrected by combo_ai_general.keras). The Keras network (Dense 12-128-256-128-5, ReLU) is evaluated
in NumPy from its saved weights because TensorFlow is not available for Python 3.14.

Usage: python -P ds006780_recommend.py <features.pkl> <participants.tsv> <out.pkl> <ref: nat|car>
       [--window primary|retest] [--exclude-med]
"""
import os, sys, io, csv, json, pickle, zipfile, warnings
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

N_TERRAINS, SEEDS_N, N_RUNS, GREEDY_K, FLOOR_MULT = 40, 4, 8, 4, 1.0
CNS_MEDS = ('adhd', 'concerta', 'focalin', 'methylphenidate', 'sertraline', 'stimulant', 'vyvanse', 'zoloft',
            'adderall')


def medication(row):
    """The medication column is duplicated in participants.tsv; each copy fills the other's gaps."""
    for k in ('medication', 'medication_dup'):
        m = (row.get(k) or '').strip()
        if m and m.lower() not in ('n/a', 'nan'):
            return m
    return ''


def is_cns_med(row):
    m = medication(row).lower()
    return any(k in m for k in CNS_MEDS)


class ComboNet:
    def __init__(self, path):
        import h5py
        z = zipfile.ZipFile(path)
        cfg = json.loads(z.read('config.json'))['config']['layers']
        f = h5py.File(io.BytesIO(z.read('model.weights.h5')), 'r')
        self.layers = []
        for L in cfg:
            if L['class_name'] == 'Dense':
                nm = L['config']['name']
                W = f[f'layers/{nm}/vars/0'][()]; b = f[f'layers/{nm}/vars/1'][()]
                self.layers.append((W, b, L['config']['activation']))

    def predict(self, x):
        h = np.asarray(x, np.float32)
        for W, b, act in self.layers:
            h = h @ W + b
            if act == 'relu': h = np.maximum(h, 0)
            elif act != 'linear': raise ValueError(act)
        return h


def _init(state):
    global N, EC, G
    warnings.filterwarnings("ignore")
    import neuron_asd.engine as _N
    import explorer_core as _EC
    _EC.enable_fast_engine(_N, verbose=False)
    N, EC, G = _N, _EC, state
    G['net'] = ComboNet(os.path.join(HERE, 'combo_ai_general.keras'))


def _axis_slope():
    """Axis units per exponent unit for the active calibration (signed: + when the TD mean is
    the steeper side, so moving toward TD raises E/I-axis position)."""
    a, t, sdt = G['exp_asd'], G['exp_td'], G['sd_td']
    s = 1.0 if t >= a else -1.0
    mode = G.get('axis', 'published')
    if mode == 'published':
        return 0.4 / (t - a) if abs(t - a) > 1e-6 else 0.0
    if mode == 'td_anchored':          # TD mean -> 1.0, TD mean - 2 SD (toward the ASD side) -> 0.6
        return s * 0.4 / (2 * sdt)
    if mode == 'td_centred':           # TD mean +/- 2 SD -> [0.6, 1.0], TD mean -> 0.8; flatter -> 0.6
        return 0.4 / (4 * sdt)         # direction fixed by convention (flatter = higher E/I = model ASD end)
    if mode == 'td_centred_groupdir':  # same scale, direction taken from the two group means (sensitivity)
        return s * 0.4 / (4 * sdt)
    raise ValueError(mode)


def _ei_from_exp(e):
    a, t = G['exp_asd'], G['exp_td']
    mode = G.get('axis', 'published')
    if mode == 'published':
        if abs(t - a) < 1e-6: return 0.8
        return float(np.clip(0.6 + (e - a) / (t - a) * 0.4, 0.6, 1.0))
    centre = 1.0 if mode == 'td_anchored' else 0.8          # both TD-centred variants put the TD mean at 0.8
    return float(np.clip(centre + _axis_slope() * (e - t), 0.6, 1.0))


def _half_width(sd):
    """Published: Margin A used as-is (exponent units). Corrected modes: converted to axis units."""
    if G.get('axis', 'published') == 'published':
        return max(0.02, sd)
    return max(0.02, abs(_axis_slope()) * sd)


def terrain_at(ei):
    fr = (ei - 0.6) / 0.4
    return {'g_nmda_ei': float(ei), 'g_nmda_ee': float(0.8 + fr * 0.2), 'low_freq_amp': float(0.15 - fr * 0.15)}


def _nonlinear(ei, combo, thr=3.0):
    vec = np.zeros(len(N.MOD_ORDER))
    for (nm, dr, sg, v) in N._modulation_moves():
        if (nm, dr) in combo: vec = vec + v
    x = np.concatenate([[ei], vec])[None, :].astype('float32')
    res = G['net'].predict(x)[0]
    return res if np.linalg.norm(res) > thr else np.zeros(len(N.BANDS))


def run_subject(item):
    sub, bands, exp, sd = item
    hw = _half_width(sd)
    c = _ei_from_exp(exp); lo, hi = max(0.6, c - hw), min(1.0, c + hw)
    if hi - lo < 1e-6: hi = min(1.0, lo + 0.02)
    refs = [terrain_at(ei) for ei in np.linspace(lo, hi, N_TERRAINS)]
    seeds = list(N.RESP_SEEDS[:SEEDS_N]); Z = np.zeros(len(N.MOD_ORDER)); moves = N._modulation_moves()
    ens = []
    for bl in refs:
        for s in seeds:
            base = N._bands_vec(bl, Z, s, N_RUNS)
            ens.append({(nm, dr): N._bands_vec(bl, vec, s, N_RUNS) - base for (nm, dr, sg, vec) in moves})
    res = EC.recommend(N, bands, G['td_mean'], ens, sigma_b=G['sigma_b'], raw_floor=G['raw_floor'],
                       floor_mult=FLOOR_MULT, conf_min=0.0, band_sigma=2.0, greedy_k=GREEDY_K,
                       ei_center=c, nonlinear_fn=_nonlinear)
    return dict(sub=sub, exp=exp, sd=sd, ei_center=c, hw=hw, d0=res['d0'], gate=res['gate'],
                singles=res['singles'][:5], n_singles=len(res['singles']), combo=res['combo'],
                nonlinear_applied=res['nonlinear_applied'],
                feasibility=[(b, need, st, (best[0] if best else None)) for (b, need, nz, st, best) in res['feasibility']])


def main():
    fpkl, ptsv, outp, ref = sys.argv[1:5]
    window = 'retest' if '--window' in sys.argv and sys.argv[sys.argv.index('--window') + 1] == 'retest' else 'primary'
    excl = '--exclude-med' in sys.argv
    axis = sys.argv[sys.argv.index('--axis') + 1] if '--axis' in sys.argv else 'published'
    meta = {r['participant_id']: r for r in csv.DictReader(open(ptsv, encoding='utf-8'), delimiter='\t')}
    feats = {r['sub']: r for r in pickle.load(open(fpkl, 'rb')) if 'error' not in r and ref in r}
    asd = [s for s in feats if meta[s]['group'] == 'ASD']
    td = [s for s in feats if meta[s]['group'] == 'TD']
    if excl:
        asd = [s for s in asd if not is_cns_med(meta[s])]
    # reference + axis always from the PRIMARY window (the retest varies only the subject's input)
    td_mean = np.mean([feats[s][ref][0] for s in td], 0)
    exp_td = float(np.mean([feats[s][ref][1] for s in td]))
    exp_asd = float(np.mean([feats[s][ref][1] for s in asd]))
    sd_td = float(np.std([feats[s][ref][1] for s in td], ddof=1))
    print(f"ref={ref} window={window} exclude_med={excl} axis={axis} | ASD {len(asd)} TD {len(td)} | "
          f"exp ASD {exp_asd:.3f} TD {exp_td:.3f} (SD {sd_td:.3f})", flush=True)
    import neuron_asd.engine as N0
    import explorer_core as EC0
    EC0.enable_fast_engine(N0, verbose=False)
    st0 = {'exp_asd': exp_asd, 'exp_td': exp_td, 'sd_td': sd_td, 'axis': axis}
    sigma_b, raw_floor = EC0.measure_floor(N0, terrain_at, list(N0.RESP_SEEDS[:SEEDS_N]), N_RUNS)
    print(f"floor: raw {raw_floor:.3f} dB; per band " + " ".join(f"{x:.3f}" for x in sigma_b), flush=True)
    state = dict(st0, td_mean=td_mean, sigma_b=sigma_b, raw_floor=raw_floor)
    key = ref if window == 'primary' else ref + '_retest'
    items = [(s, feats[s][key][0], feats[s][key][1], feats[s][key][3]) for s in sorted(asd) if key in feats[s]]
    with Pool(8, initializer=_init, initargs=(state,)) as pool:
        out = pool.map(run_subject, items, chunksize=1)
    pickle.dump(dict(ref=ref, window=window, exclude_med=excl, axis=axis, sd_td=sd_td, exp_asd=exp_asd, exp_td=exp_td,
                     td_mean=td_mean, sigma_b=sigma_b, raw_floor=raw_floor, results=out),
                open(outp, 'wb'))
    ns = sum(1 for r in out if r['singles'])
    nc = sum(1 for r in out if len(r['combo'][0]) >= 2)
    print(f"done: {len(out)} subjects | effective single {ns} | effective combination (>=2 moves) {nc}", flush=True)


if __name__ == '__main__':
    main()
