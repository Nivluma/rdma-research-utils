#!/usr/bin/env python3
"""Cross-window reuse, route-weight skew and representation/capacity break-even on real route traces.

Stdlib only. Reads run logs containing 'prompt=<ids>' and 'route <pos> <layer> id@w ...' lines
(the format printed by warpgrid/src/models/deepseek1214/run.cpp at 98277090). No weights are read.
Identical traces (repeat runs) are counted once.

Outputs one JSON document and a markdown summary. All cache results are trace replays (simulations),
not measured throughput.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

EXPERT_WEIGHTS = 3 * 2304 * 5120          # weights per routed expert
NATIVE_BYTES = 18_800_640                 # MXFP4 payload incl. E8M0 scales (4.25 bpw)
GIB = 1 << 30


def expert_bytes(bpw):
    return EXPERT_WEIGHTS * bpw / 8


def parse_log(path):
    prompt_len, routes = None, defaultdict(dict)
    with open(path, errors='replace') as f:
        for line in f:
            if prompt_len is None and ' prompt=' in line and 'load_s=' in line:
                ids = line.split(' prompt=')[1].split()[0]
                prompt_len = len([x for x in ids.split(',') if x != ''])
            elif line.startswith('route '):
                parts = line.split()
                if len(parts) != 9 or not (parts[1].isdigit() and parts[2].isdigit()) or not all('@' in x for x in parts[3:]):
                    continue  # other 'route ...' diagnostics
                pos, layer = int(parts[1]), int(parts[2])
                sel = []
                for item in parts[3:]:
                    e, w = item.split('@')
                    sel.append((int(e), float(w)))
                routes[pos][layer] = sel
    if not routes or prompt_len is None:
        return None
    positions = sorted(routes)
    if positions != list(range(len(positions))):
        return None
    if any(len(routes[p]) != 40 for p in positions):
        return None
    return {'path': path, 'prompt_len': prompt_len, 'routes': [routes[p] for p in positions]}


def trace_hash(tr):
    h = hashlib.sha256()
    for pos in tr['routes']:
        for layer in range(40):
            h.update(repr(pos[layer]).encode())
    return h.hexdigest()


def uses(pos):
    return [(layer, e) for layer in range(40) for e, _ in pos[layer]]


def weight_skew(tr, decode_only=True):
    start = tr['prompt_len'] if decode_only else 0
    rank_w = [0.0] * 6
    sq_rank = [0.0] * 6
    n = 0
    for pos in tr['routes'][start:]:
        for layer in range(40):
            ws = sorted((w for _, w in pos[layer]), reverse=True)
            tot = sum(ws)
            sq = sum(w * w for w in ws)
            for i, w in enumerate(ws):
                rank_w[i] += w / tot
                sq_rank[i] += w * w / sq
            n += 1
    return {'mean_weight_share_by_rank': [x / n for x in rank_w],
            'mean_sq_weight_share_by_rank': [x / n for x in sq_rank], 'layer_tokens': n}


def window_union(tr, windows):
    dec = tr['routes'][tr['prompt_len']:]
    out = {}
    for w in windows:
        if w > len(dec):
            continue
        ratios = []
        for s in range(0, len(dec) - w + 1):
            distinct = set()
            for pos in dec[s:s + w]:
                distinct.update(uses(pos))
            ratios.append(len(distinct) / (240 * w))
        out[w] = sum(ratios) / len(ratios)
    return out


def reuse_distance(tr, bounds):
    last = {}
    hist = defaultdict(int)
    first_in_decode, total = 0, 0
    for t, pos in enumerate(tr['routes']):
        for u in uses(pos):
            if t >= tr['prompt_len']:
                total += 1
                if u not in last:
                    first_in_decode += 1
                else:
                    d = t - last[u]
                    for b in bounds:
                        if d <= b:
                            hist[b] += 1
            last[u] = t
    return {'compulsory_fraction': first_in_decode / total,
            'reuse_within': {str(b): hist[b] / total for b in bounds}, 'decode_uses': total}


def simulate(tr, capacity_bytes, bpw, policy):
    """Replay prompt+decode; count bytes missed during decode. Prompt fills the cache.
    Within one position, the 240 uses are processed layer by layer (union per layer)."""
    size = expert_bytes(bpw)
    slots = int(capacity_bytes // size)
    seq = []
    for t, pos in enumerate(tr['routes']):
        for layer in range(40):
            for e, _ in pos[layer]:
                seq.append((t, (layer, e)))
    misses = 0
    if policy == 'lru':
        from collections import OrderedDict
        cache = OrderedDict()
        for t, u in seq:
            if u in cache:
                cache.move_to_end(u)
            else:
                if t >= tr['prompt_len']:
                    misses += 1
                if slots:
                    cache[u] = True
                    if len(cache) > slots:
                        cache.popitem(last=False)
    else:  # Belady / OPT
        import heapq
        nxt = [0] * len(seq)
        seen = {}
        for i in range(len(seq) - 1, -1, -1):
            nxt[i] = seen.get(seq[i][1], 1 << 60)
            seen[seq[i][1]] = i
        cache = {}
        heap = []
        for i, (t, u) in enumerate(seq):
            if u in cache:
                cache[u] = nxt[i]
                heapq.heappush(heap, (-nxt[i], u))
                continue
            if t >= tr['prompt_len']:
                misses += 1
            if not slots:
                continue
            if len(cache) >= slots:
                while not (heap[0][1] in cache and cache[heap[0][1]] == -heap[0][0]):
                    heapq.heappop(heap)  # stale entry
                if -heap[0][0] <= nxt[i]:
                    continue  # bypass: incoming item is reused no sooner than every cached one
                del cache[heapq.heappop(heap)[1]]
            cache[u] = nxt[i]
            heapq.heappush(heap, (-nxt[i], u))
    gaps = len(tr['routes']) - tr['prompt_len']
    return misses * size / gaps


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--logs', nargs='+', required=True, help='log files or globs')
    p.add_argument('--out-json', required=True)
    p.add_argument('--out-md', required=True)
    p.add_argument('--capacities-gib', default='0,8,24,32,64,128')
    p.add_argument('--bpw', default='4.25,3.85,3.5,2.5,2.0,1.0')
    args = p.parse_args(argv)
    paths = sorted({x for g in args.logs for x in (glob.glob(g) or [g])})
    traces, seen = [], {}
    for path in paths:
        tr = parse_log(path)
        if tr is None:
            continue
        h = trace_hash(tr)
        if h in seen:
            seen[h].append(os.path.basename(path))
            continue
        seen[h] = [os.path.basename(path)]
        tr['hash'] = h
        traces.append(tr)
    caps = [float(x) for x in args.capacities_gib.split(',')]
    bpws = [float(x) for x in args.bpw.split(',')]
    windows = [1, 2, 3, 4, 5, 8, 16, 32]
    bounds = [1, 2, 4, 8, 16, 32, 64, 1 << 30]
    result = {'note': 'trace replay; not measured throughput', 'traces': []}
    all_union = set()
    for tr in traces:
        gaps = len(tr['routes']) - tr['prompt_len']
        if gaps < 4:
            continue
        for pos in tr['routes']:
            all_union.update(uses(pos))
        entry = {'files': seen[tr['hash']], 'prompt_len': tr['prompt_len'], 'decode_positions': gaps,
                 'weight_skew': weight_skew(tr), 'window_union_ratio': window_union(tr, windows),
                 'reuse': reuse_distance(tr, bounds), 'miss_MB_per_token': {}}
        for pol in ('lru', 'opt'):
            for cap in caps:
                for b in bpws:
                    entry['miss_MB_per_token'][f'{pol}:{cap:g}GiB:{b:g}bpw'] = simulate(tr, cap * GIB, b, pol) / 1e6
        result['traces'].append(entry)
    result['distinct_experts_all_traces'] = len(all_union)
    with open(args.out_json, 'w') as f:
        json.dump(result, f, indent=1)

    md = ['# Route-trace reuse and representation/capacity replay', '',
          'Trace replay of logged greedy routes (decode positions only, prompt warms the cache). '
          'Simulation, not measured throughput. Identical repeat traces are merged.', '']
    md.append(f'Distinct (layer, expert) pairs touched across all traces: {len(all_union)} of 15360.')
    md.append('')
    md.append('| trace | prompt | decode | top-1 weight share | top-2 | sq-weight share ranks 3-6 | compulsory | reuse <=1 tok | <=8 | W=2 union/use | W=5 | W=16 |')
    md.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for e in result['traces']:
        ws = e['weight_skew']['mean_weight_share_by_rank']
        sq = e['weight_skew']['mean_sq_weight_share_by_rank']
        wu = e['window_union_ratio']
        md.append(f"| {e['files'][0]} | {e['prompt_len']} | {e['decode_positions']} | {ws[0]:.3f} | {ws[1]:.3f} | {sum(sq[2:]):.3f} | "
                  f"{e['reuse']['compulsory_fraction']:.3f} | {e['reuse']['reuse_within']['1']:.3f} | {e['reuse']['reuse_within']['8']:.3f} | "
                  f"{wu.get(2, float('nan')):.3f} | {wu.get(5, float('nan')):.3f} | {wu.get(16, float('nan')):.3f} |")
    md.append('')
    md.append('Miss traffic (MB per decode token) for a fixed physical cache capacity as the representation shrinks.')
    md.append('Column = bits per weight of every routed expert (4.25 = native MXFP4). OPT is Belady, an upper bound for any online policy.')
    for e in result['traces']:
        md.append('')
        md.append(f"**{e['files'][0]}** ({e['decode_positions']} decode positions)")
        md.append('')
        md.append('| policy:capacity | ' + ' | '.join(f'{b:g} bpw' for b in bpws) + ' |')
        md.append('|---|' + '---|' * len(bpws))
        for pol in ('lru', 'opt'):
            for cap in caps:
                row = [e['miss_MB_per_token'][f'{pol}:{cap:g}GiB:{b:g}bpw'] for b in bpws]
                md.append(f'| {pol}:{cap:g} GiB | ' + ' | '.join(f'{x:.0f}' for x in row) + ' |')
    with open(args.out_md, 'w') as f:
        f.write('\n'.join(md) + '\n')
    print(json.dumps({'traces': len(result['traces']), 'distinct': len(all_union)}))


if __name__ == '__main__':
    sys.exit(main())
