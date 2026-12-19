#!/usr/bin/env python3
"""Bandwidth, capacity and representation break-even math for alternative routed-expert encodings.

Stdlib only. Every constant below is a measured value from the archived 1214 record (file and
line given) or an explicit assumption. Optional inputs:
  --route-json  output of route_reuse.py (real route traces) for weight skew and window unions
  --probe-json  output of basis_probe (real or synthetic) for entropy, spectra and coarse errors
Prints a markdown report. Nothing here is a throughput measurement.
"""
import argparse
import json
import math
import sys

# ----------------------------------------------------------------- measured constants
I, H = 2304, 5120
W_PER_EXPERT = 3 * I * H                          # 35,389,440 weights
NATIVE_BYTES = 18_800_640                         # report l.87, admission.hpp payload
N_EXPERTS = 40 * 384                              # routed experts in the 40-layer text backbone
ROUTED_STORE = N_EXPERTS * NATIVE_BYTES           # 288.78 GB, logs/palette-all.txt
USES_PER_TOKEN = 240                              # 40 layers x 6
CKPT_BW = 359.115e6                               # report l.15, measured source sweep (B/s)
SSD_READ_BW = 3.34e9                              # report l.185, internal SSD read service estimate
SSD_WRITE_BW = 1.50e9                             # report l.185
PEER_BW = 1.43e9                                  # report l.376, observed peer read rate
GEMV_BW_2CHIP = 280.2e9                           # report l.15, two-chip GEMV probe projection
CKPT_PER_TOKEN = 520.893e6                        # report l.15, extended-v6 source bytes per visible gap
COMPULSORY_EXT = 393.608e6                        # report l.320, perfect retention after first miss, extended trace
COMPULSORY_PROSE = 736.063e6                      # report l.263, first-use bytes per interval, lunar prose
LOGICAL_DENSE = 8_522_661_440                     # logs/compute-throughput.txt dense_B per gap
LOGICAL_ROUTED = 4_512_153_600                    # logs/compute-throughput.txt routed_B per gap
# logs/exposed-repeat.txt, extended-v6-repeat, seconds per visible gap
EXPOSED = dict(wall=4.011051, io=2.574744, cold=1.251603, scratch=0.657523, dense=0.050554,
               io_other=0.615064, gemv=0.713154, other=0.723153)
# Capacity assumptions (report l.72-73): internal SSD free 98 and 90 GiB at preflight, 20 GiB reserve each;
# current scratch tier 32 GiB + 24 GiB bank; recommended GPU working set 12.71 GB per node.
GIB = 1 << 30
TIERS = {
    'current scratch 32 GiB (Node 01)': 32 * GIB,
    'scratch 32 + bank 24 GiB': 56 * GIB,
    'both internal SSDs minus 20 GiB reserve': (98 - 20 + 90 - 20) * GIB,
    'unified memory, 2 x 8 GiB for experts (optimistic)': 16 * GIB,
}


def bytes_at(bpw):
    return W_PER_EXPERT * bpw / 8


def table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--route-json', default='')
    p.add_argument('--probe-json', default='')
    args = p.parse_args(argv)
    route = json.load(open(args.route_json)) if args.route_json else None
    probe = json.load(open(args.probe_json)) if args.probe_json else None
    md = ['# Break-even math for alternative routed-expert representations', '',
          'Derived from measured constants in the archived 1214 record; cited inline in breakeven.py. '
          'Conditional bounds, not throughput measurements.', '']

    # 1. Amdahl ceiling from the measured exposed-time split
    e = EXPOSED
    md += ['## 1. Ceiling from the measured exposed-time split (extended-v6-repeat)', '',
           'If a representation scales only routed-expert bytes by c, the cold and scratch terms scale by c. '
           'Dense, other I/O, GEMV and CPU work are unchanged; decode work adds to them unless it is free.', '']
    rows = []
    for c in (1.0, 0.85, 0.75, 0.5, 0.25, 0.0):
        wall = (e['cold'] + e['scratch']) * c + e['dense'] + e['io_other'] + e['gemv'] + e['other']
        wall2 = (e['cold'] + e['scratch'] + e['io_other']) * c + e['dense'] + e['gemv'] + e['other']
        rows.append([f'{c:.2f}', f'{wall:.3f}', f'{1 / wall:.3f}', f'{wall2:.3f}', f'{1 / wall2:.3f}'])
    md += [table(rows, ['bytes ratio c', 'wall s (io_other fixed)', 'TPS', 'wall s (io_other scales)', 'TPS']), '',
           f'Even c = 0 (free, infinitely compressed experts) leaves {e["gemv"] + e["other"] + e["dense"]:.2f}-'
           f'{e["gemv"] + e["other"] + e["dense"] + e["io_other"]:.2f} s per token in this engine: a representation change '
           'alone cannot reach 1 TPS without the compute/dispatch work.', '']

    # 2. Source bandwidth: bits per weight needed for a target rate
    md += ['## 2. Bits per weight needed at a given source bandwidth', '',
           'Required bpw = 4.25 x BW / (TPS x native bytes per token). Uses the measured per-token traffic, '
           'assumes hit ratios unchanged (smaller items fit more, see section 4).', '']
    rows = []
    for name, per_tok in (('measured ckpt reads, extended-v6 (520.9 MB)', CKPT_PER_TOKEN),
                          ('compulsory with perfect retention, extended (393.6 MB)', COMPULSORY_EXT),
                          ('first-use bytes, lunar prose (736.1 MB)', COMPULSORY_PROSE)):
        for bw_name, bw in (('ckpt 0.359 GB/s', CKPT_BW), ('internal SSD 3.34 GB/s', SSD_READ_BW)):
            rows.append([name, bw_name] + [f'{4.25 * bw / (t * per_tok):.2f}' for t in (1, 3, 10, 20)])
    md += [table(rows, ['traffic', 'source', 'bpw @1 TPS', '@3', '@10', '@20']), '',
           'Values above 4.25 mean the source is not the binding limit at that rate. Below ~2 bpw no published '
           'post-training method has shown quality preservation on fine-grained MoE experts. QMoE reached ~0.8 bpw on '
           'SwitchTransformer-c2048, a far more redundant architecture.', '']

    # 3. Capacity cliff
    md += ['## 3. Capacity cliff: bpw at which the whole routed store becomes resident', '']
    rows = []
    for name, cap in TIERS.items():
        bpw = cap * 8 / (N_EXPERTS * W_PER_EXPERT)
        rows.append([name, f'{cap / 1e9:.1f}', f'{bpw:.2f}', f'{cap / NATIVE_BYTES:.0f}'])
    md += [table(rows, ['tier', 'GB', 'max bpw for full residency', 'native experts that fit']), '',
           f'Native store {ROUTED_STORE / 1e9:.2f} GB. Only the internal-SSD tier comes within reach of known 2-bit '
           'methods. Then the cold checkpoint drive leaves the critical path and the per-token source becomes the '
           'internal SSD (3.34 GB/s per node), a 9.3x faster path.', '']
    rows = []
    ssd_cap = TIERS['both internal SSDs minus 20 GiB reserve']
    for bpw in (4.25, 3.0, 2.5, 2.2, 2.0):
        fits = 'yes' if N_EXPERTS * bytes_at(bpw) <= ssd_cap else 'no'
        per_tok = USES_PER_TOKEN * bytes_at(bpw)
        for hit in (0.0, 0.4, 0.6):
            miss = per_tok * (1 - hit)
            t1 = miss / SSD_READ_BW
            t2 = miss / (2 * SSD_READ_BW)
            rows.append([f'{bpw}', fits, f'{per_tok / 1e9:.2f}', f'{hit:.1f}', f'{miss / 1e9:.2f}', f'{1 / t1:.2f}', f'{1 / t2:.2f}'])
    md += ['Storage-only ceiling if the full store were resident on internal SSD (RAM hit ratio assumed). '
           'Rows marked no do not fit and keep the checkpoint drive on the miss path:', '',
           table(rows, ['bpw', 'fits SSD tier', 'logical GB/token', 'RAM hit', 'SSD GB/token', 'TPS 1 SSD', 'TPS 2 SSDs']), '']

    # 4. Lossless / exact encodings
    md += ['## 4. Exact (lossless) re-encoding', '']
    lossless = None
    if probe and probe.get('global_lossless', {}).get('all'):
        g = probe['global_lossless']['all']
        lossless = g
        md.append(f"Probe ({probe.get('source')}): H(code) {g['H_code_bits']:.3f}, best conditional bound "
                  f"{g['entropy_bound_bpw']:.3f} bpw, static Huffman {g['huffman0_bpw']:.3f}, scale-context Huffman "
                  f"{g['huffman_scalectx_bpw']:.3f} bpw versus 4.25 native.")
        md.append('')
    md.append('Decode-on-miss break-even (compressed at rest, native in RAM): saving per native byte is '
              '(1-c)/BW_src - 1/D_decode, so decode throughput must exceed BW_src/(1-c).')
    md.append('')
    rows = []
    for c in ((lossless['huffman_scalectx_bpw'] / 4.25,) if lossless else ()) + (0.95, 0.9, 0.85, 0.8):
        rows.append([f'{c:.3f}', f'{CKPT_BW / (1 - c) / 1e9:.2f}', f'{SSD_READ_BW / (1 - c) / 1e9:.1f}',
                     f'{(1 - c) * COMPULSORY_EXT / 1e6:.0f}'])
    md += [table(rows, ['bytes ratio c', 'min decode GB/s vs ckpt', 'vs internal SSD', 'MB saved/token (compulsory, ext.)']), '',
           'Exact encodings cannot exceed the entropy bound. They help only on the slow checkpoint path, and only with '
           'multi-core decode. On the SSD path they need a GPU decoder fused into the GEMV (DFloat11, QMoE style).', '']

    # 5. Shared basis / low rank
    md += ['## 5. Shared bases, dictionaries and low rank: storage break-even', '']
    rows = []
    for bc in (4.25, 8, 16):
        r_lr = I * H * 4.25 / ((I + H) * bc)
        r_lr2 = r_lr / 2
        r_sb = H * 4.25 / bc
        rows.append([f'{bc}', f'{r_lr:.0f}', f'{r_lr2:.0f}', f'{min(r_sb, I):.0f}', f'{I * min(r_sb, I) * bc / (I * H * 4.25):.2f}'])
    md += [table(rows, ['coef bits', 'per-expert low-rank r for parity', 'r for 2x', 'shared-basis r for parity (cap I)',
                        'shared-basis bytes ratio at that r']), '',
           'A shared hidden-side basis V (H x r) costs I x r coefficients per part per expert, plus a resident basis. '
           f'At r = I = {I} the coefficient matrix alone is {I / H:.0%} of native at equal precision, so a shared '
           'basis saves traffic only if held-out energy at r <= I is close to 1. Resident basis cost at r = I in BF16: '
           f'{40 * 3 * H * I * 2 / 1e9:.2f} GB, displacing {40 * 3 * H * I * 2 / NATIVE_BYTES:.0f} native experts of cache.', '']
    if probe:
        for L in probe.get('layers', []):
            sp = L.get('spectrum') or []
            ranks = L.get('spectrum_ranks', [])
            for s in sp[:1]:
                for k in ('w1', 'w3', 'w2'):
                    if k in s:
                        md.append(f"layer {L['layer']} expert {s['expert']} {k}: rank for 99% energy {s[k]['rank_for_0.99']} of {I}; "
                                  f"energy at r={ranks[-1] if ranks else '?'}: {s[k]['energy_at_rank'][-1]:.4f}")
            sub = L.get('subspace')
            if sub:
                for k in ('w1', 'w3', 'w2'):
                    if k in sub and sub.get('big_ranks'):
                        md.append(f"layer {L['layer']} shared basis {k}: held-out energy at r={sub['big_ranks']} "
                                  f"{[round(x, 4) for x in sub[k]['big_heldout_energy']]} vs null {sub['big_random_null']}")
        md.append('')

    # 6. Selective decompression by route weight
    md += ['## 6. Hierarchical / selective decompression by route weight', '']
    if route and route.get('traces'):
        shares = [t['weight_skew']['mean_weight_share_by_rank'] for t in route['traces']]
        sq = [t['weight_skew']['mean_sq_weight_share_by_rank'] for t in route['traces']]
        n = sum(t['weight_skew']['layer_tokens'] for t in route['traces'])
        avg = [sum(s[i] * t['weight_skew']['layer_tokens'] for s, t in zip(shares, route['traces'])) / n for i in range(6)]
        avg_sq = [sum(s[i] * t['weight_skew']['layer_tokens'] for s, t in zip(sq, route['traces'])) / n for i in range(6)]
        md.append('Real traces, decode positions, layer-token weighted: weight share by rank '
                  + ', '.join(f'{x:.3f}' for x in avg) + '; squared-weight share ' + ', '.join(f'{x:.3f}' for x in avg_sq) + '.')
        md.append('')
        coarse = {}
        if lossless:
            ce = lossless.get('coarse_rel_err', {})
            coarse = {'3-bit (drop mantissa)': (3.25, ce.get('drop_mantissa_3bit')), '2-bit': (2.25, ce.get('two_level_2bit'))}
        else:
            coarse = {'3-bit (drop mantissa)': (3.25, None), '2-bit': (2.25, None)}
        rows = []
        for name, (bpw, err) in coarse.items():
            for k in (1, 2, 3):
                per_tok = 40 * (k * NATIVE_BYTES + (6 - k) * bytes_at(bpw))
                tail = sum(avg_sq[k:])
                rows.append([name, k, f'{per_tok / 1e9:.2f}', f'{1 - per_tok / LOGICAL_ROUTED:.1%}', f'{tail:.3f}',
                             f'{tail * err:.4f}' if err is not None else 'probe'])
        md += [table(rows, ['coarse tier', 'full-precision top-k', 'GB/token (no cache)', 'saving',
                            'sq-weight mass coarse', 'weighted rel. error proxy']), '',
               'The error proxy is sum over coarse ranks of (route weight share)^2 x relative weight error, a first-order '
               'proxy of the change in the routed sum. It is not a quality result. Prior real-weight 3- and 2-bit trials '
               'changed routing (logs/palette-all.txt).', '']
        wu = [t['window_union_ratio'] for t in route['traces'] if '5' in t['window_union_ratio']]
        if wu:
            md.append('Cross-window reuse: distinct experts per use for perfectly accepted windows of W tokens, mean over traces: '
                      + ', '.join(f"W={w}: {sum(x[w] for x in wu if w in x) / sum(1 for x in wu if w in x):.3f}"
                                  for w in ('2', '3', '4', '5', '8')) + '.')
            md.append('')
    print('\n'.join(md))


if __name__ == '__main__':
    sys.exit(main())
