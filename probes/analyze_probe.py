#!/usr/bin/env python3
"""Summarize a basis_probe JSON against criteria fixed before any real weights were probed.

Stdlib only. Usage: analyze_probe.py PROBE.json [--md OUT.md] [--verdict-json OUT.json]

Pre-registered criteria (falsification thresholds, written 2026-12-15 before real data):
  E1 exact re-encoding     realizable scale-context Huffman saving vs 4.25 bpw; < 10% = marginal
  E2 cross-expert exact    drop of H(code | scale) when conditioning on another expert, the
                           leave-one-out mean, the shared expert or a permutation-matched neuron;
                           all drops < 0.05 bit/weight = falsified
  E3 block dedup           duplicate 16-byte blocks beyond an iid null; excess < 0.1% = falsified
  A1 neuron dictionary     union max-cos mean < 2x coordinate-shuffle null and < 1% of sampled
                           neurons above cos 0.5 = merging / neuron dictionaries falsified
  A2 shared component      leave-one-out mean leaves >= 90% residual energy and |cos| to the
                           shared expert < 0.1 = shared-base + delta falsified as a byte saver
  A3 per-expert low rank   rank for 99% energy >= 794 (2x saving at 4.25-bit factors) = falsified
  A4 shared hidden basis   held-out energy at the largest tested rank < 0.99 = falsified as exact-
                           quality basis; reported with the random-subspace null
  A5 coarse tiers          relative weight error of 3-/2-bit bit-plane tiers; > 1% energy = quality
                           risk at least comparable to the rejected 3.5/2.5 bpw palette trials
"""
import argparse
import json
import sys


def mean(stat):
    return stat.get('mean') if isinstance(stat, dict) and stat.get('n') else None


def fmt(x, nd=4):
    return 'n/a' if x is None else f'{x:.{nd}f}'


def analyze(d):
    layers = d.get('layers', [])
    v = {'source': d.get('source'), 'layers': [L['layer'] for L in layers], 'criteria': {}}
    md = [f"# basis_probe summary ({d.get('source')})", '',
          f"Layers {v['layers']}; bytes read {d.get('bytes_read', 0) / 1e9:.2f} GB; timing {d.get('timing_s')}; "
          f"truncated by deadline: {d.get('truncated_by_deadline')}", '']
    g = d.get('global_lossless', {}).get('all')
    if g:
        save = 1 - g['huffman_scalectx_bpw'] / 4.25
        bound = 1 - g['entropy_bound_bpw'] / 4.25
        v['criteria']['E1'] = {'realizable_saving': save, 'entropy_bound_saving': bound, 'marginal': save < 0.10}
        md += ['## Exact', '',
               f"E1: H(code) {g['H_code_bits']:.3f}, H(code|scale) {g['H_code_given_scale']:.3f}, H(code|prev) "
               f"{g['H_code_given_prev']:.3f}, H(code|prev2) {g['H_code_given_prev2']:.3f}, H(code|above) {g['H_code_given_above']:.3f}; "
               f"H(scale) {g['H_scale_bits']:.3f}, H(scale|prev) {g['H_scale_given_prev']:.3f}. Bound {g['entropy_bound_bpw']:.3f} bpw, "
               f"static Huffman {g['huffman0_bpw']:.3f}, scale-context Huffman {g['huffman_scalectx_bpw']:.3f} -> realizable saving "
               f"{save:.1%} (bound {bound:.1%}). {'MARGINAL' if save < 0.10 else 'material'}.", '']
    drops, dedup_excess = [], []
    for L in layers:
        p = L.get('pairs', {})
        for k in ('w1', 'w3', 'w2'):
            if k not in p:
                continue
            hs = mean(p[k].get('H_code_given_scale'))
            for key in ('H_code_given_scale_and_other_expert', 'H_code_given_scale_and_loo_mean', 'H_code_given_scale_and_shared'):
                m = mean(p[k].get(key))
                if hs is not None and m is not None:
                    drops.append((L['layer'], k, key, hs - m))
        n = L.get('neurons')
        if n and n.get('H_code_given_matched_neuron') is not None:
            drops.append((L['layer'], 'w1w3w2', 'matched_neuron', n['H_code_self_samples'] - n['H_code_given_matched_neuron']))
        dd = L.get('dedup')
        if dd:
            dedup_excess.append(dd['dup_fraction_codes'] - dd['iid_null_dup_fraction'])
    if drops:
        best = max(drops, key=lambda x: x[3])
        v['criteria']['E2'] = {'max_drop_bits': best[3], 'where': best[:3], 'falsified': best[3] < 0.05}
        md.append(f"E2: largest drop in conditional code entropy from any cross-expert predictor {best[3]:.4f} bit/weight "
                  f"({best[0]} {best[1]} {best[2]}). {'FALSIFIED' if best[3] < 0.05 else 'NOT falsified'} (threshold 0.05).")
    if dedup_excess:
        mx = max(dedup_excess)
        v['criteria']['E3'] = {'max_excess_dup_fraction': mx, 'falsified': mx < 0.001}
        md.append(f"E3: largest duplicate-block excess over iid null {mx:.5f}. {'FALSIFIED' if mx < 0.001 else 'NOT falsified'}.")
    md.append('')

    md += ['## Approximate', '', '| layer | union max-cos (null) | frac >0.5 | shared-exp max-cos (null) | LOO-mean residual energy w1/w3/w2 | cos shared w1/w3/w2 | rank@99% w1/w3/w2 | shared-basis held-out @big (null) |',
           '|---|---|---|---|---|---|---|---|']
    a1, a2, a3, a4 = [], [], [], []
    for L in layers:
        n, p, sub = L.get('neurons', {}), L.get('pairs', {}), L.get('subspace', {})
        um, un = mean(n.get('max_cos_vs_union_of_others')), mean(n.get('null_max_cos_vs_union'))
        sm, sn = mean(n.get('max_cos_vs_shared_expert')), mean(n.get('null_max_cos_vs_shared_expert'))
        f5 = n.get('frac_union_gt_0.5')
        if um is not None:
            a1.append((L['layer'], um, un, f5))
        rel = [mean(p.get(k, {}).get('rel_residual_energy_vs_loo_mean')) for k in ('w1', 'w3', 'w2')]
        csh = [mean(p.get(k, {}).get('cos_shared_aligned')) for k in ('w1', 'w3', 'w2')]
        if any(x is not None for x in rel):
            a2.append((L['layer'], rel, csh))
        ranks = ['n/a'] * 3
        for s in L.get('spectrum', []):
            if s.get('expert', -1) >= 0:
                ranks = [s[k]['rank_for_0.99'] for k in ('w1', 'w3', 'w2')]
                a3.append((L['layer'], ranks))
                break
        big = 'n/a'
        if sub.get('big_ranks'):
            he = [sub[k]['big_heldout_energy'][-1] for k in ('w1', 'w3', 'w2') if k in sub and sub[k]['big_heldout_energy']]
            if he:
                big = f"{min(he):.3f}-{max(he):.3f} @r={sub['big_ranks'][-1]} ({sub['big_random_null'][-1]:.3f})"
                a4.append((L['layer'], max(he), sub['big_ranks'][-1], sub['big_random_null'][-1]))
        md.append(f"| {L['layer']} | {fmt(um, 3)} ({fmt(un, 3)}) | {fmt(f5, 4)} | {fmt(sm, 3)} ({fmt(sn, 3)}) | "
                  f"{'/'.join(fmt(x, 3) for x in rel)} | {'/'.join(fmt(x, 3) for x in csh)} | {'/'.join(map(str, ranks))} | {big} |")
    md.append('')
    if a1:
        worst = max(a1, key=lambda x: x[1] / max(x[2] or 1e-9, 1e-9))
        fals = all(x[1] < 2 * (x[2] or 0) and (x[3] or 0) < 0.01 for x in a1)
        v['criteria']['A1'] = {'max_ratio_to_null': worst[1] / worst[2] if worst[2] else None, 'falsified': fals}
        md.append(f"A1 neuron dictionary/merging: worst layer {worst[0]} union max-cos {worst[1]:.3f} vs null {fmt(worst[2], 3)}. "
                  f"{'FALSIFIED' if fals else 'NOT falsified'}.")
    if a2:
        fals = all(all(r is None or r >= 0.9 for r in x[1]) and all(c is None or abs(c) < 0.1 for c in x[2]) for x in a2)
        minrel = min(r for x in a2 for r in x[1] if r is not None)
        v['criteria']['A2'] = {'min_rel_residual': minrel, 'falsified': fals}
        md.append(f"A2 shared base + delta: minimum leave-one-out residual energy {minrel:.3f}. {'FALSIFIED' if fals else 'NOT falsified'}.")
    if a3:
        mn = min(r for x in a3 for r in x[1])
        v['criteria']['A3'] = {'min_rank_for_99pct': mn, 'falsified': mn >= 794}
        md.append(f"A3 per-expert low rank: smallest rank for 99% energy {mn} (2x needs <= 794). {'FALSIFIED' if mn >= 794 else 'NOT falsified'}.")
    if a4:
        mx = max(x[1] for x in a4)
        v['criteria']['A4'] = {'max_heldout_energy': mx, 'rank': a4[0][2], 'null': a4[0][3], 'falsified': mx < 0.99}
        md.append(f"A4 shared hidden basis: best held-out energy {mx:.4f} at r={a4[0][2]} (null {a4[0][3]:.3f}). "
                  f"{'FALSIFIED' if mx < 0.99 else 'NOT falsified'} as a near-exact basis.")
    if g:
        ce = g.get('coarse_rel_err', {})
        v['criteria']['A5'] = ce
        md.append(f"A5 coarse tiers (relative weight-error energy vs native FP4): drop-mantissa 3-bit {fmt(ce.get('drop_mantissa_3bit'))}, "
                  f"2-bit {fmt(ce.get('two_level_2bit'))}, sign-only {fmt(ce.get('sign_only_1bit'))}. Quality must be measured; "
                  f"> 0.01 flagged as risky.")
    md.append('')
    return v, '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('probe')
    p.add_argument('--md', default='')
    p.add_argument('--verdict-json', default='')
    a = p.parse_args(argv)
    with open(a.probe) as f:
        d = json.load(f)
    v, md = analyze(d)
    if a.md:
        open(a.md, 'w').write(md)
    else:
        print(md)
    if a.verdict_json:
        json.dump(v, open(a.verdict_json, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
