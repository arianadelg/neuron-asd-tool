"""Manuscript Tables 1, 2 and S5 for the 28 Sheffield subjects, recomputed with a chosen axis calibration.

Exact method of neuron_asd_tables.py (numba engine, Margin A, 40 terrains, 4 seeds x 8 runs, measured
floor, gain ranking, greedy combinations corrected by the combination network; effective combination =
two or more targets, as in the manuscript), on the published 120-s window, native reference, same-cohort
TD reference (TD_ORDA). Only the axis calibration changes:
  published    group means -> 0.6 / 1.0, Margin A in exponent units (the manuscript as submitted)
  td_centred   TD mean +/- 2 SD -> [0.6, 1.0], flatter exponent toward 0.6, Margin A converted to axis units
  td_centred_groupdir   same scale, direction from the two group means (sensitivity)

Usage: python -P sheffield_tables.py <feat_sheffield.pkl> <out_dir> <mode>
"""
import os, sys, csv, json, pickle, warnings
from collections import Counter
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import ds006780_recommend as R
from duration_analysis import TABLE1


def md_table(header, rows):
    out = "| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |\n"
    return out + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows)


def main():
    fpkl, out, mode = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    F = {r['name']: r for r in pickle.load(open(fpkl, 'rb')) if 'error' not in r}
    ASD = sorted((k for k, r in F.items() if r['group'] == 'ASD'), key=lambda s: int(s[3:]))
    TD = [k for k, r in F.items() if r['group'] == 'TD']
    et = np.array([F[k]['W']['A120'][1] for k in TD])
    import neuron_asd.engine as N0, explorer_core as EC0
    EC0.enable_fast_engine(N0, verbose=False)
    sigma_b, raw_floor = EC0.measure_floor(N0, R.terrain_at, list(N0.RESP_SEEDS[:4]), 8)
    state = dict(exp_asd=float(np.mean([F[k]['W']['A120'][1] for k in ASD])), exp_td=float(et.mean()),
                 sd_td=float(et.std(ddof=1)), axis=mode, td_mean=np.mean([F[k]['W']['A120'][0] for k in TD], 0),
                 sigma_b=sigma_b, raw_floor=raw_floor)
    print(f"mode={mode} | ASD {len(ASD)} TD {len(TD)} | exp ASD {state['exp_asd']:.3f} TD {state['exp_td']:.3f} "
          f"(SD {state['sd_td']:.3f}) | floor {raw_floor:.3f}", flush=True)
    items = [(k, *F[k]['W']['A120'][:2], F[k]['W']['A120'][3]) for k in ASD]
    with Pool(8, initializer=R._init, initargs=(state,)) as pool:
        res = pool.map(R.run_subject, items, chunksize=1)
    pickle.dump(dict(state=state, results=res), open(os.path.join(out, f'sheffield_{mode}.pkl'), 'wb'))

    t1, t2, s5 = [], [], []
    for r in res:
        nm = r['sub']
        if r['singles']:
            t, d, g, c = r['singles'][0]; t1.append((nm, f'{t} {d}', f'{g:.2f}', f'{c:.2f}'))
            for k, (t, d, g, c) in enumerate(r['singles'][:5], 1):
                s5.append((nm if k == 1 else '', k, f'{t} {d}', f'{g:.2f}', f'{c:.2f}'))
        else:
            t1.append((nm, 'No effective single modulation', '—', '—')); s5.append((nm, '—', 'no effective single modulation', '—', '—'))
        mv, cg, cc = r['combo']
        if len(mv) >= 2:
            t2.append((nm, ' + '.join(f'{a} {b}' for a, b in mv), f'{cg:.2f}', f'{cc:.2f}', f"{100 * cg / r['d0']:.0f}%"))
        else:
            t2.append((nm, 'No effective combination', '—', '—', '—'))
    H1 = ['Subject', 'Leading single modulation', 'Gain (dB)', 'Confidence']
    H2 = ['Subject', 'Optimal combination', 'Total gain (dB)', 'Confidence', 'Reduction']
    H5 = ['Subject', 'Rank', 'Modulation (target - direction)', 'Gain (dB)', 'Confidence']
    for name, H, rows in (('table1', H1, t1), ('table2', H2, t2), ('tableS5', H5, s5)):
        with open(os.path.join(out, f'sheffield_{mode}_{name}.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(H); w.writerows(rows)
    lead = {r['sub']: (f"{r['singles'][0][0]} {r['singles'][0][1]}" if r['singles'] else None) for r in res}
    eff = [l for l in lead.values() if l]
    reds = [float(r[4].rstrip('%')) for r in t2 if r[4] != '—']
    summ = dict(mode=mode, effective_single=len(eff), effective_combo=len(reds),
                combo_reduction_median=float(np.median(reds)) if reds else None,
                combo_reduction_range=(min(reds), max(reds)) if reds else None,
                leading=dict(Counter(eff).most_common()), n_distinct=len(set(eff)),
                at_bounds=int(sum(r['ei_center'] in (0.6, 1.0) for r in res)),
                same_leading_as_manuscript=int(sum(lead[k] == TABLE1[k] for k in ASD)),
                changed_vs_manuscript=[(k, TABLE1[k], lead[k]) for k in ASD if lead[k] != TABLE1[k]])
    json.dump(summ, open(os.path.join(out, f'sheffield_{mode}_summary.json'), 'w'), indent=1)
    with open(os.path.join(out, f'sheffield_{mode}_tables.md'), 'w', encoding='utf-8') as f:
        f.write(f"<!-- axis calibration: {mode}; effective singles {len(eff)}/28, effective combinations "
                f"{len(reds)}/28" + (f", median reduction {np.median(reds):.0f}%" if reds else "") + " -->\n\n")
        f.write("**Table 1.** Best single modulation per subject (ranked by gain toward TD).\n\n" + md_table(H1, t1))
        f.write("\n**Table 2.** Optimal modulation combination per subject.\n\n" + md_table(H2, t2))
        f.write("\n**Table S5.** Per-subject top-5 ranked shortlist of single modulations.\n\n" + md_table(H5, s5))
    print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
