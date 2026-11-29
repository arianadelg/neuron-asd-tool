"""Neuron ASD pipeline, Section 2.4 preprocessing applied to OpenNeuro ds006780 (SFARI, children 8-13 y).

Identical to the published pipeline except for three dataset-driven adaptations:
  * notch at 60 Hz (US mains) instead of 50 Hz;
  * the resting recording is 1-min eyes-open blocks: each block is conditioned separately and the
    ROI signals are concatenated in run order until the 120 s analysis window is filled;
  * the 11-channel harmonized ROI of the paper is used as-is (all 13 candidates exist here).
Native reference = primary; common average reference over the 64 scalp channels = sensitivity.

Usage: python -P ds006780_features.py <bids_root> <participants.tsv> <out_dir>
"""
import os, sys, glob, csv, warnings
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

ROI11 = ['C1', 'C2', 'C3', 'C4', 'CPz', 'Fz', 'Pz', 'FC1', 'FC2', 'CP1', 'CP2']
LINE_HZ = 60.0
WIN_S = 120.0


def _init():
    global app, N, mne, EEG64
    warnings.filterwarnings("ignore")
    import mne as _mne
    _mne.set_log_level("ERROR")
    from neuron_asd import app as _app
    import neuron_asd.engine as _N
    app, N, mne = _app, _N, _mne
    EEG64 = _mne.channels.make_standard_montage('biosemi64').ch_names


def _condition(raw, car):
    raw = raw.copy()
    if car:
        raw.pick([c for c in EEG64 if c in raw.ch_names])
        raw.set_eeg_reference('average', projection=False, verbose='ERROR')
    have = [c for c in ROI11 if c in raw.ch_names]
    raw.pick(have)
    if abs(raw.info['sfreq'] - N.FS) > 1e-6:
        raw.resample(N.FS, verbose='ERROR')
    raw.filter(0.5, 80.0, verbose='ERROR')
    raw.notch_filter(LINE_HZ, verbose='ERROR')
    return raw.get_data().mean(axis=0), len(have)


def _feats(sig, n_windows=6):
    """Same as neuron_asd_tables.feats(): bands, exponent, R2, Margin-A SD (6 windows)."""
    bands, exp, r2 = app._features_from_signal(sig)
    w = len(sig) // n_windows; es = []
    for i in range(n_windows):
        seg = sig[i * w:(i + 1) * w]
        if len(seg) >= N.FS * 2:
            try: es.append(app._features_from_signal(seg)[1])
            except Exception: pass
    sd = float(np.std(es)) if len(es) >= 2 else 0.05
    return np.asarray(bands, float), float(exp), float(r2), sd


def _scan_days(sub_dir, sub):
    days = {}
    p = os.path.join(sub_dir, f"{sub}_scans.tsv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding='utf-8'), delimiter='\t'):
            days[os.path.basename(r.get('filename', ''))] = (r.get('acq_time') or '')[:10]
    return days


def process(args):
    sub, sub_dir = args
    try:
        files = sorted(glob.glob(os.path.join(sub_dir, 'eeg', f'{sub}_task-Restingstate_run-*_eeg.bdf')))
        days = _scan_days(sub_dir, sub)
        out = {'sub': sub, 'n_runs': len(files), 'runs': [], 'per_run': []}
        sigs = {False: [], True: []}
        for fp in files:
            raw = app._load_raw(fp)
            for car in (False, True):
                s, nroi = _condition(raw, car)
                sigs[car].append(s)
            run = os.path.basename(fp).split('_run-')[1][:2]
            day = days.get(os.path.basename(fp), '')
            out['runs'].append((run, day, len(sigs[False][-1]) / N.FS, nroi))
            try:
                _, e1, r21 = app._features_from_signal(sigs[False][-1][:int(60 * N.FS)])
            except Exception:
                e1, r21 = np.nan, np.nan
            out['per_run'].append((run, day, e1, r21))
        n = int(WIN_S * N.FS)
        for car in (False, True):
            key = 'car' if car else 'nat'
            # primary window: runs in order until 120 s; retest window: the following runs
            acc, used = [], []
            for i, s in enumerate(sigs[car]):
                if sum(map(len, acc)) >= n: break
                acc.append(s); used.append(i)
            if sum(map(len, acc)) >= n:
                sig = np.concatenate(acc)[:n]
                out[key] = _feats(sig); out[key + '_runs'] = [out['runs'][i][0] for i in used]
                out[key + '_days'] = sorted({out['runs'][i][1] for i in used})
            # retest window: the LAST blocks not used above (session dates are not distributed, so
            # taking blocks from the end maximises separation in time from the primary window)
            idx = [i for i in range(len(sigs[car])) if i not in used]
            pick = []
            for i in reversed(idx):
                if sum(len(sigs[car][j]) for j in pick) >= n: break
                pick.insert(0, i)
            if pick and sum(len(sigs[car][j]) for j in pick) >= n:
                sig2 = np.concatenate([sigs[car][j] for j in pick])[:n]
                out[key + '_retest'] = _feats(sig2)
                out[key + '_retest_runs'] = [out['runs'][j][0] for j in pick]
        return out
    except Exception as e:
        return {'sub': sub, 'error': repr(e)}


def main():
    root, ptsv, outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    meta = {r['participant_id']: r for r in csv.DictReader(open(ptsv, encoding='utf-8'), delimiter='\t')}
    subs = [s for s, r in meta.items() if r['group'] in ('ASD', 'TD') and r['completed_Resting_state'] == 'yes'
            and os.path.isdir(os.path.join(root, s))]
    print(f"{len(subs)} subjects", flush=True)
    with Pool(8, initializer=_init) as pool:
        res = pool.map(process, [(s, os.path.join(root, s)) for s in subs], chunksize=1)
    import pickle
    pickle.dump(res, open(os.path.join(outdir, 'features.pkl'), 'wb'))
    errs = [r for r in res if 'error' in r]
    print(f"done: {len(res) - len(errs)} ok, {len(errs)} errors", flush=True)
    for r in errs: print('  ', r['sub'], r['error'])


if __name__ == '__main__':
    main()
