"""Summaries for the ds006780 replication (reviewer comments C1, C2, C4, C5).

Usage: python -P ds006780_analyze.py <features.pkl> <participants.tsv> <rec_dir> <out_dir>
rec_dir holds rec_nat.pkl, rec_car.pkl, rec_nat_retest.pkl, rec_nat_nomed.pkl (any may be missing).
"""
import os, sys, csv, json, pickle, math
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ds006780_recommend import medication, is_cns_med

RNG = np.random.default_rng(20261124)
EI_NOISE = 0.05                       # app.analyze_subject default (N.EI_NOISE absent)
SHEFFIELD_REF = {'nat': 1.327, 'car': 1.370}
SHEFFIELD_T1 = (['5HT2A Agonist'] * 7 + ['D2_dopamine Agonist'] * 6 + ['Serotonin Decrease'] * 4 +
                ['NMDA (NR2B) Agonist'] * 4 + ['GABA_B Inhibitor', 'D2_dopamine Inhibitor'])


def ei_class(e, ref):
    d = e - ref
    return 'higher' if d < -EI_NOISE else ('lower' if d > EI_NOISE else 'typical')


def boot_ci(x, f=np.mean, n=5000):
    x = np.asarray(x, float)
    b = [f(RNG.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_diff(a, b, n=5000):
    a, b = np.asarray(a), np.asarray(b)
    d = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cohen_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X)); beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta; s2 = res @ res / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return beta, se


def icc_a1(x, y):
    """ICC(A,1), two-way, absolute agreement, single measure (McGraw & Wong)."""
    Y = np.column_stack([x, y]); n, k = Y.shape; gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def norm_entropy(labels):
    c = Counter(labels); p = np.array(list(c.values()), float) / len(labels)
    return float(-(p * np.log(p)).sum() / math.log(len(c))) if len(c) > 1 else 0.0


def lead(r):
    return f"{r['singles'][0][0]} {r['singles'][0][1]}" if r['singles'] else None


def main():
    fpkl, ptsv, rec_dir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    meta = {r['participant_id']: r for r in csv.DictReader(open(ptsv, encoding='utf-8'), delimiter='\t')}
    F = {r['sub']: r for r in pickle.load(open(fpkl, 'rb'))}
    S = {}

    # ---------------- cohort
    ok = {s: r for s, r in F.items() if 'error' not in r and 'nat' in r}
    S['cohort'] = {g: dict(
        n_downloaded=sum(1 for s in F if meta[s]['group'] == g),
        n_analyzed=sum(1 for s in ok if meta[s]['group'] == g),
        excluded=[(s, F[s].get('error', f"{F[s].get('n_runs')} blocks (<120 s)")) for s in F
                  if meta[s]['group'] == g and s not in ok],
        age_mean=float(np.mean([float(meta[s]['age']) for s in ok if meta[s]['group'] == g])),
        age_sd=float(np.std([float(meta[s]['age']) for s in ok if meta[s]['group'] == g], ddof=1)),
        n_female=sum(1 for s in ok if meta[s]['group'] == g and meta[s]['sex'] == 'f'),
        runs=Counter(F[s]['n_runs'] for s in ok if meta[s]['group'] == g),
    ) for g in ('ASD', 'TD')}
    ASD = sorted(s for s in ok if meta[s]['group'] == 'ASD'); TD = sorted(s for s in ok if meta[s]['group'] == 'TD')

    # ---------------- aperiodic placement, both references
    for ref in ('nat', 'car'):
        ea = np.array([ok[s][ref][1] for s in ASD]); et = np.array([ok[s][ref][1] for s in TD])
        r2 = np.array([ok[s][ref][2] for s in ASD + TD])
        td_ref = float(et.mean())
        cls = Counter(ei_class(e, td_ref) for e in ea)
        S[f'exponent_{ref}'] = dict(
            td_mean=td_ref, td_sd=float(et.std(ddof=1)), asd_mean=float(ea.mean()), asd_sd=float(ea.std(ddof=1)),
            asd_range=(float(ea.min()), float(ea.max())), diff=float(ea.mean() - td_ref),
            diff_ci=boot_diff(ea, et), cohen_d=cohen_d(ea, et), n_above_ref=int((ea > td_ref).sum()),
            classes=dict(cls), fit_r2_median=float(np.median(r2)), fit_r2_min=float(r2.min()),
            n_r2_below_0p9=int((r2 < 0.9).sum()))

        # reference stability (Table 3 analogue): 200 subsets per size
        full = [ei_class(e, td_ref) for e in ea]; rows = []
        for k in (3, 6, 12, 20, 30):
            if k > len(et): continue
            means, agree = [], []
            for _ in range(200):
                sub = RNG.choice(et, k, replace=False); m = sub.mean(); means.append(m)
                agree.append(np.mean([ei_class(e, m) == c for e, c in zip(ea, full)]))
            lo, hi = np.percentile(means, [2.5, 97.5])
            rows.append(dict(k=k, mean=float(np.mean(means)), sd=float(np.std(means)), lo=float(lo), hi=float(hi),
                             width=float(hi - lo), agreement=float(np.mean(agree))))
        S[f'ref_stability_{ref}'] = rows

        # cross-cohort: adult Sheffield reference vs this cohort's own TD reference
        adult = SHEFFIELD_REF[ref]
        S[f'cross_cohort_{ref}'] = dict(
            adult_ref=adult, own_ref=td_ref, offset=float(adult - td_ref),
            agreement=float(np.mean([ei_class(e, adult) == c for e, c in zip(ea, full)])),
            classes_vs_adult=dict(Counter(ei_class(e, adult) for e in ea)))

    # ---------------- age (C4)
    for g, subs in (('TD', TD), ('ASD', ASD)):
        age = np.array([float(meta[s]['age']) for s in subs]); e = np.array([ok[s]['nat'][1] for s in subs])
        b, se = ols(e, [age]); r = float(np.corrcoef(age, e)[0, 1])
        S[f'age_{g}'] = dict(slope_per_year=float(b[1]), ci=(float(b[1] - 1.96 * se[1]), float(b[1] + 1.96 * se[1])),
                             r=r, n=len(subs))
    subs = ASD + TD
    y = np.array([ok[s]['nat'][1] for s in subs]); grp = np.array([1.0 if s in ASD else 0.0 for s in subs])
    age = np.array([float(meta[s]['age']) for s in subs]); sex = np.array([1.0 if meta[s]['sex'] == 'f' else 0.0 for s in subs])
    b, se = ols(y, [grp]); b2, se2 = ols(y, [grp, age, sex])
    S['group_diff_adjusted'] = dict(unadjusted=(float(b[1]), float(se[1])), age_sex_adjusted=(float(b2[1]), float(se2[1])),
                                    age_coef=(float(b2[2]), float(se2[2])))

    # ---------------- medication (C4)
    med = {s: medication(meta[s]) for s in ASD}
    cns = [s for s in ASD if is_cns_med(meta[s])]
    none = [s for s in ASD if med[s].lower() == 'no']
    other = [s for s in ASD if s not in cns and s not in none]
    td_ref = S['exponent_nat']['td_mean']
    ec = np.array([ok[s]['nat'][1] for s in cns]); en = np.array([ok[s]['nat'][1] for s in none])
    S['medication'] = dict(
        n_cns=len(cns), n_none=len(none), n_other_or_unknown=len(other),
        cns_list=[(s, med[s]) for s in cns], other_list=[(s, med[s] or 'not recorded') for s in other],
        exp_cns=float(ec.mean()), exp_none=float(en.mean()), diff=float(ec.mean() - en.mean()),
        diff_ci=boot_diff(ec, en), cohen_d=cohen_d(ec, en),
        classes_cns=dict(Counter(ei_class(e, td_ref) for e in ec)),
        classes_none=dict(Counter(ei_class(e, td_ref) for e in en)))

    # ---------------- block-to-block and window-to-window variability (C1/C2)
    pr = [(s, [x[2] for x in ok[s]['per_run'] if np.isfinite(x[2])]) for s in ASD + TD]
    pr = [(s, v) for s, v in pr if len(v) >= 2]
    within = np.array([np.std(v, ddof=1) for s, v in pr])
    allv = np.concatenate([v for s, v in pr]); subj_means = np.array([np.mean(v) for s, v in pr])
    S['block_variability'] = dict(n=len(pr), within_sd_median=float(np.median(within)),
                                  within_sd_iqr=(float(np.percentile(within, 25)), float(np.percentile(within, 75))),
                                  between_sd=float(subj_means.std(ddof=1)), total_sd=float(allv.std(ddof=1)))
    rt = [s for s in ASD + TD if 'nat_retest' in ok[s]]
    x = np.array([ok[s]['nat'][1] for s in rt]); y2 = np.array([ok[s]['nat_retest'][1] for s in rt])
    mA = np.array([ok[s]['nat'][3] for s in rt])
    S['window_retest'] = dict(n=len(rt), n_asd=sum(1 for s in rt if s in ASD), icc=icc_a1(x, y2),
                              r=float(np.corrcoef(x, y2)[0, 1]), mean_abs_diff=float(np.mean(np.abs(x - y2))),
                              marginA_median=float(np.median(mA)),
                              frac_absdiff_within_2marginA=float(np.mean(np.abs(x - y2) <= 2 * np.maximum(mA, 0.02))),
                              retest_runs=dict(Counter('+'.join(ok[s]['nat_retest_runs']) for s in rt)),
                              primary_runs=dict(Counter('+'.join(ok[s]['nat_runs']) for s in rt)))
    rta = [s for s in rt if s in ASD]
    S['window_retest']['class_agreement_asd'] = float(np.mean(
        [ei_class(ok[s]['nat'][1], td_ref) == ei_class(ok[s]['nat_retest'][1], td_ref) for s in rta]))

    # ---------------- recommendations
    def load(name):
        p = os.path.join(rec_dir, name)
        return pickle.load(open(p, 'rb')) if os.path.exists(p) else None
    R = {k: load(f'rec_{k}.pkl') for k in ('nat', 'car', 'nat_retest', 'nat_nomed')}
    rows_t1, rows_t2, rows_s5 = [], [], []
    for key, rec in R.items():
        if rec is None: continue
        res = rec['results']; leads = [lead(r) for r in res]
        eff = [l for l in leads if l]
        combos = [r for r in res if len(r['combo'][0]) >= 2]
        red = [100 * r['combo'][1] / r['d0'] for r in combos if r['d0'] > 0]
        S[f'rec_{key}'] = dict(
            n=len(res), exp_asd_axis=rec['exp_asd'], exp_td_axis=rec['exp_td'], floor=rec['raw_floor'],
            n_effective_single=len(eff), n_effective_combo=len(combos),
            combo_reduction_median=float(np.median(red)) if red else None,
            combo_reduction_range=(float(min(red)), float(max(red))) if red else None,
            leading=dict(Counter(eff).most_common()), n_distinct_leading=len(set(eff)),
            entropy=norm_entropy(eff) if eff else 0.0,
            d0_median=float(np.median([r['d0'] for r in res])),
            ei_center_at_bounds=int(sum(1 for r in res if r['ei_center'] in (0.6, 1.0))))
        if key == 'nat':
            for r in res:
                if r['singles']:
                    t, d, g, c = r['singles'][0]; rows_t1.append((r['sub'], f'{t} {d}', f'{g:.2f}', f'{c:.2f}'))
                    for k, (t, d, g, c) in enumerate(r['singles'][:5], 1):
                        rows_s5.append((r['sub'] if k == 1 else '', k, f'{t} {d}', f'{g:.2f}', f'{c:.2f}'))
                else:
                    rows_t1.append((r['sub'], 'No effective single modulation', '-', '-'))
                    rows_s5.append((r['sub'], '-', 'no effective single modulation', '-', '-'))
                mv, cg, cc = r['combo']
                if len(mv) >= 2:
                    rows_t2.append((r['sub'], ' + '.join(f'{a} {b}' for a, b in mv), f'{cg:.2f}', f'{cc:.2f}',
                                    f"{100 * cg / r['d0']:.0f}%"))
                else:
                    rows_t2.append((r['sub'], 'No effective combination', '-', '-', '-'))
    S['sheffield_leading'] = dict(Counter(SHEFFIELD_T1).most_common())
    S['sheffield_entropy'] = norm_entropy(SHEFFIELD_T1)

    def agree(a, b, subset=None):
        A = {r['sub']: r for r in a['results']}; B = {r['sub']: r for r in b['results']}
        ks = [k for k in A if k in B and (subset is None or k in subset)]
        same = [lead(A[k]) == lead(B[k]) for k in ks]
        both = [k for k in ks if lead(A[k]) and lead(B[k])]
        top5 = [lead(A[k]) in [f'{t} {d}' for t, d, g, c in B[k]['singles'][:5]] for k in both]
        return dict(n=len(ks), same_leading=float(np.mean(same)), n_both_effective=len(both),
                    same_leading_when_both=float(np.mean([lead(A[k]) == lead(B[k]) for k in both])) if both else None,
                    lead_in_other_top5=float(np.mean(top5)) if top5 else None,
                    effective_status_agree=float(np.mean([bool(lead(A[k])) == bool(lead(B[k])) for k in ks])))
    if R['nat'] and R['nat_retest']: S['retest_recommendation'] = agree(R['nat'], R['nat_retest'])
    if R['nat'] and R['car']: S['car_vs_nat_recommendation'] = agree(R['nat'], R['car'])
    if R['nat'] and R['nat_nomed']:
        S['nomed_vs_all_recommendation'] = agree(R['nat'], R['nat_nomed'])
        cnsset = set(cns)
        A = {r['sub']: r for r in R['nat']['results']}
        S['medication']['leading_cns'] = dict(Counter(lead(A[s]) or 'none' for s in cns if s in A))
        S['medication']['leading_none'] = dict(Counter(lead(A[s]) or 'none' for s in none if s in A))

    # ---------------- write
    def w(name, header, rows):
        with open(os.path.join(out, name), 'w', newline='', encoding='utf-8') as f:
            c = csv.writer(f); c.writerow(header); c.writerows(rows)
    w('ds006780_table1_leading_single.csv', ['Subject', 'Leading single modulation', 'Gain (dB)', 'Confidence'], rows_t1)
    w('ds006780_table2_combination.csv', ['Subject', 'Optimal combination', 'Total gain (dB)', 'Confidence', 'Reduction'], rows_t2)
    w('ds006780_tableS5_top5.csv', ['Subject', 'Rank', 'Modulation', 'Gain (dB)', 'Confidence'], rows_s5)
    feat_rows = []
    for s in ASD + TD:
        r = ok[s]
        feat_rows.append([s, meta[s]['group'], meta[s]['age'], meta[s]['sex'], medication(meta[s]) or 'not recorded',
                          'yes' if is_cns_med(meta[s]) else 'no', r['n_runs'], '+'.join(r['nat_runs']),
                          f"{r['nat'][1]:.4f}", f"{r['nat'][2]:.4f}", f"{r['nat'][3]:.4f}", f"{r['car'][1]:.4f}",
                          f"{r['nat_retest'][1]:.4f}" if 'nat_retest' in r else '',
                          '+'.join(r.get('nat_retest_runs', [])),
                          ' '.join(f'{v:.3f}' for v in r['nat'][0])])
    w('ds006780_per_subject_features.csv',
      ['Subject', 'Group', 'Age', 'Sex', 'Medication (as recorded)', 'CNS-active medication', 'Resting blocks',
       'Primary window blocks', 'Exponent (native)', 'FOOOF R2', 'Margin A SD', 'Exponent (CAR)',
       'Exponent retest window (native)', 'Retest window blocks', 'Band powers dB (delta theta alpha beta gamma)'],
      feat_rows)
    json.dump(S, open(os.path.join(out, 'ds006780_summary.json'), 'w'), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))


if __name__ == '__main__':
    main()
