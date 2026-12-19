#!/usr/bin/env python3
"""Build a bounded, read-only tensor plan for basis_probe from the official 1214 checkpoint.

Stdlib only. Reads config.json, model.safetensors.index.json and the JSON headers of the shards
that hold the sampled experts. It never reads tensor payloads, never writes inside the model
directory and refuses unpinned metadata unless --allow-unpinned (synthetic tests only).

Plan format (tab separated, path last):
  T layer expert(-1=shared) w1|w3|w2 weight|scale mxfp4|fp8 rows cols abs_offset nbytes path
"""
import argparse
import hashlib
import json
import os
import random
import re
import struct
import sys
from collections import Counter, defaultdict

PINNED = {
    'config.json': '8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879',
    'model.safetensors.index.json': 'defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e',
}
HF_NAMES = {'w1': 'gate_proj', 'w3': 'up_proj', 'w2': 'down_proj'}
MAX_HEADER = 100 << 20
MAX_META = 64 << 20


def sha256_file(path, limit=MAX_META):
    size = os.path.getsize(path)
    if size > limit:
        raise SystemExit(f'metadata file too large: {path}')
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def read_header(path):
    with open(path, 'rb') as f:  # read-only, header bytes only
        raw = f.read(8)
        if len(raw) != 8:
            raise SystemExit(f'short safetensors header: {path}')
        (n,) = struct.unpack('<Q', raw)
        if not 0 < n <= MAX_HEADER:
            raise SystemExit(f'implausible header length {n}: {path}')
        header = json.loads(f.read(n))
    return 8 + n, header


def candidates(layer, expert, mat, part):
    hf = HF_NAMES[mat]
    if expert >= 0:
        stems = [f'layers.{layer}.ffn.experts.{expert}.{mat}', f'model.layers.{layer}.mlp.experts.{expert}.{hf}',
                 f'model.layers.{layer}.mlp.experts.{expert}.{mat}']
    else:
        stems = [f'layers.{layer}.ffn.shared_experts.{mat}', f'model.layers.{layer}.mlp.shared_experts.{hf}',
                 f'model.layers.{layer}.mlp.shared_experts.{mat}']
    suffixes = ['.weight'] if part == 'weight' else ['.scale', '.weight_scale_inv']
    return [s + x for s in stems for x in suffixes]


def route_usage(log_path):
    """Count (layer, expert) uses from 'route <pos> <layer> id@w ...' lines of a run log."""
    use = defaultdict(Counter)
    with open(log_path, errors='replace') as f:
        for line in f:
            if line.startswith('route '):
                parts = line.split()
                layer = int(parts[2])
                for item in parts[3:]:
                    use[layer][int(item.split('@')[0])] += 1
    return use


def choose_experts(args, layer, usage):
    if args.experts:
        return sorted({int(x) for x in args.experts.split(',')})
    rng = random.Random(args.seed * 1000 + layer)
    chosen = []
    if usage and args.prefer_used:
        chosen = [e for e, _ in usage.get(layer, Counter()).most_common(args.prefer_used)]
    pool = [e for e in range(args.n_experts) if e not in chosen]
    rng.shuffle(pool)
    chosen += pool[:max(0, args.experts_per_layer - len(chosen))]
    return sorted(chosen[:args.experts_per_layer])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--layers', default='0,3,10,20,30,39')
    p.add_argument('--experts-per-layer', type=int, default=8)
    p.add_argument('--experts', default='', help='explicit comma list, same for every layer')
    p.add_argument('--prefer-used', type=int, default=0, help='take this many most-used experts per layer from --route-log')
    p.add_argument('--route-log', default='')
    p.add_argument('--seed', type=int, default=1214)
    p.add_argument('--no-shared', action='store_true')
    p.add_argument('--inter', type=int, default=2304)
    p.add_argument('--hidden', type=int, default=5120)
    p.add_argument('--n-layers', type=int, default=40)
    p.add_argument('--n-experts', type=int, default=384)
    p.add_argument('--max-read-gib', type=float, default=8.0)
    p.add_argument('--allow-unpinned', action='store_true', help='synthetic tests only')
    args = p.parse_args(argv)

    model = os.path.realpath(args.model_dir)
    if not os.path.isdir(model):
        raise SystemExit(f'not a directory: {model}')
    if inside(args.out, model):
        raise SystemExit('refusing to write inside the model directory')
    for name, digest in PINNED.items():
        got = sha256_file(os.path.join(model, name))
        if got != digest and not args.allow_unpinned:
            raise SystemExit(f'unexpected {name}: {got}')
    with open(os.path.join(model, 'model.safetensors.index.json')) as f:
        weight_map = json.load(f)['weight_map']

    layers = [int(x) for x in args.layers.split(',') if x != '']
    if any(not 0 <= l < args.n_layers for l in layers):
        raise SystemExit('layer out of range')
    usage = route_usage(args.route_log) if args.route_log else {}
    I, H = args.inter, args.hidden
    headers = {}
    rows_out, total = [], 0
    for layer in layers:
        experts = choose_experts(args, layer, usage)
        if any(not 0 <= e < args.n_experts for e in experts):
            raise SystemExit('expert out of range')
        for expert in experts + ([] if args.no_shared else [-1]):
            fmt = 'mxfp4' if expert >= 0 else 'fp8'
            for mat in ('w1', 'w3', 'w2'):
                r, c = (I, H) if mat != 'w2' else (H, I)
                for part in ('weight', 'scale'):
                    name = next((n for n in candidates(layer, expert, mat, part) if n in weight_map), None)
                    if name is None:
                        if expert < 0:
                            raise SystemExit(f'shared expert tensor missing for layer {layer} {mat} {part}; use --no-shared')
                        raise SystemExit(f'tensor missing: layer {layer} expert {expert} {mat} {part}')
                    shard = os.path.join(model, weight_map[name])
                    if not inside(shard, model) or not os.path.isfile(shard):
                        raise SystemExit(f'shard outside model dir or missing: {shard}')
                    if shard not in headers:
                        headers[shard] = read_header(shard)
                    base, header = headers[shard]
                    meta = header[name]
                    start, end = meta['data_offsets']
                    nbytes = end - start
                    if fmt == 'mxfp4':
                        want = r * c // 2 if part == 'weight' else r * (c // 32)
                    else:
                        want = r * c if part == 'weight' else -(-r // 32) * -(-c // 32)
                    if nbytes != want:
                        raise SystemExit(f'{name}: {nbytes} bytes, expected {want} for {fmt} {r}x{c} ({meta.get("dtype")} {meta.get("shape")})')
                    if base + end > os.path.getsize(shard):
                        raise SystemExit(f'{name}: range beyond end of shard')
                    rows_out.append((layer, expert, mat, part, fmt, r, c, base + start, nbytes, shard, meta.get('dtype'), meta.get('shape')))
                    total += nbytes
    if total > args.max_read_gib * (1 << 30):
        raise SystemExit(f'plan reads {total} bytes, above --max-read-gib')
    dtypes = Counter((x[4], x[3], x[10]) for x in rows_out)
    with open(args.out, 'w') as f:
        f.write('# basis-plan v1\n')
        f.write(f'# model_dir {model}\n# layers {",".join(map(str, layers))} seed {args.seed} shared {not args.no_shared}\n')
        f.write(f'# tensors {len(rows_out)} bytes {total} est_read_s_at_330MBps {total / 330e6:.1f}\n')
        for k, v in sorted(dtypes.items(), key=str):
            f.write(f'# dtype {k[0]} {k[1]} {k[2]} count {v}\n')
        for x in rows_out:
            f.write('\t'.join(['T'] + [str(v) for v in x[:9]] + [x[9]]) + '\n')
    print(json.dumps({'plan': os.path.realpath(args.out), 'tensors': len(rows_out), 'bytes': total,
                      'est_read_s_at_330MBps': round(total / 330e6, 1), 'layers': layers}))


if __name__ == '__main__':
    sys.exit(main())
