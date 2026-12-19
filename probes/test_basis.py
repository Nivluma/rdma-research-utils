#!/usr/bin/env python3
"""Synthetic tests for phase2/basis. Stdlib unittest only; builds basis_probe into ../build.

Run: python3 -m unittest discover -s phase2/basis/tests -v     (from the checkout root)
"""
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
BUILD = os.path.join(ROOT, 'build')
BIN = os.path.join(BUILD, 'basis_probe_test')
sys.path.insert(0, ROOT)
import analyze_probe  # noqa: E402
import route_reuse  # noqa: E402

FP4 = [0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6]


def fp8_value(i):
    e, m = (i >> 3) & 15, i & 7
    v = math.ldexp(1 + m / 8, e - 7) if e else math.ldexp(m, -9)
    return -v if i & 128 else v


def build():
    if not os.path.exists(BIN) or os.path.getmtime(BIN) < os.path.getmtime(os.path.join(ROOT, 'basis_probe.cpp')):
        os.makedirs(BUILD, exist_ok=True)
        subprocess.check_call(['c++', '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra', '-Werror',
                               os.path.join(ROOT, 'basis_probe.cpp'), '-o', BIN])


def run_synthetic(family, tmp, I=256, H=1024, K=4, extra=()):
    out = os.path.join(tmp, f'{family}.json')
    subprocess.check_call([BIN, '--synthetic', family, '--syn-layers', '1', '--syn-experts', str(K), '--syn-inter', str(I),
                           '--syn-hidden', str(H), '--samples', '24', '--subspace-rank', '64', '--subspace-big', '128,256',
                           '--threads', '4', '--out', out, *extra], stderr=subprocess.DEVNULL)
    with open(out) as f:
        return json.load(f)


class SyntheticFamilies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()
        cls.tmp = tempfile.mkdtemp(dir=BUILD)
        cls.res = {f: run_synthetic(f, cls.tmp) for f in ('iid', 'shared', 'permuted', 'lowrank', 'sharedbasis')}
        cls.ver = {f: analyze_probe.analyze(d)[0]['criteria'] for f, d in cls.res.items()}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def L(self, f):
        return self.res[f]['layers'][0]

    def test_iid_has_no_redundancy(self):
        v = self.ver['iid']
        self.assertTrue(v['E2']['falsified'], v['E2'])
        self.assertTrue(v['E3']['falsified'])
        self.assertTrue(v['A1']['falsified'], v['A1'])
        self.assertTrue(v['A2']['falsified'])
        self.assertTrue(v['A4']['falsified'])
        n = self.L('iid')['neurons']
        self.assertLess(abs(n['max_cos_vs_other_expert']['mean'] - n['null_max_cos_vs_other_expert']['mean']), 0.01)
        sub = self.L('iid')['subspace']
        for k in ('w1', 'w3', 'w2'):
            for got, null in zip(sub[k]['heldout_energy'], sub['random_null']):
                self.assertLess(abs(got - null), 0.02)
        # Gaussian experts are full rank: 99% energy needs most of the 256 dimensions
        self.assertGreater(self.L('iid')['spectrum'][0]['w1']['rank_for_0.99'], 200)

    def test_shared_component_is_detected(self):
        v = self.ver['shared']
        self.assertFalse(v['E2']['falsified'])
        self.assertGreater(v['E2']['max_drop_bits'], 0.5)
        self.assertFalse(v['A1']['falsified'])
        self.assertFalse(v['A2']['falsified'])
        self.assertLess(v['A2']['min_rel_residual'], 0.3)

    def test_permutation_needs_matching(self):
        L = self.L('permuted')
        p = L['pairs']['w1']
        aligned_drop = p['H_code_given_scale']['mean'] - p['H_code_given_scale_and_other_expert']['mean']
        self.assertLess(aligned_drop, 0.05)  # positions are scrambled
        n = L['neurons']
        self.assertGreater(n['max_cos_vs_other_expert']['mean'], 0.95)
        self.assertGreater(n['H_code_self_samples'] - n['H_code_given_matched_neuron'], 1.0)
        self.assertLess(n['H_code_self_samples'] - n['H_code_given_aligned_neuron'], 0.05)

    def test_low_rank_is_detected(self):
        sp = self.L('lowrank')['spectrum'][0]['w1']
        ranks = self.L('lowrank')['spectrum_ranks']
        self.assertGreater(sp['energy_at_rank'][ranks.index(64)], 0.95)
        self.assertLessEqual(sp['rank_for_0.9'], 64)
        # no cross-expert sharing in this family
        self.assertTrue(self.ver['lowrank']['A1']['falsified'])

    def test_shared_basis_is_detected(self):
        sub = self.L('sharedbasis')['subspace']
        for k in ('w1', 'w3', 'w2'):
            self.assertGreater(sub[k]['big_heldout_energy'][0], 0.9)  # r=128 = planted rank
        self.assertLess(sub['big_random_null'][0], 0.2)
        iid = self.L('iid')['subspace']
        self.assertLess(iid['w1']['big_heldout_energy'][0], 0.2)

    def test_lossless_fields_consistent(self):
        g = self.res['iid']['global_lossless']['all']
        self.assertLessEqual(g['entropy_bound_bpw'], g['huffman_scalectx_bpw'] + 1e-9)
        self.assertLessEqual(g['H_code_given_scale'], g['H_code_bits'] + 1e-9)
        self.assertLess(g['H_code_bits'], 4.0)
        ce = g['coarse_rel_err']
        self.assertLess(ce['drop_mantissa_3bit'], ce['two_level_2bit'])
        self.assertLess(ce['two_level_2bit'], ce['sign_only_1bit'])
        self.assertLess(ce['sign_only_1bit'], 1.0)


# ----------------------------------------------------------------- fake checkpoint
def write_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, bytes)"""
    header, blobs, off = {}, [], 0
    for name, (dt, shape, data) in tensors.items():
        header[name] = {'dtype': dt, 'shape': shape, 'data_offsets': [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def fake_model(root, I=64, H=256, layers=(0, 1), experts=4, seed=7):
    rng = random.Random(seed)
    weight_map, truth = {}, {}
    for layer in layers:
        tensors = {}
        for e in list(range(experts)) + [-1]:
            for mat in ('w1', 'w3', 'w2'):
                r, c = (I, H) if mat != 'w2' else (H, I)
                stem = f'layers.{layer}.ffn.experts.{e}.{mat}' if e >= 0 else f'layers.{layer}.ffn.shared_experts.{mat}'
                if e >= 0:
                    w = bytes(rng.randrange(256) for _ in range(r * c // 2))
                    s = bytes(rng.randrange(118, 131) for _ in range(r * (c // 32)))
                    tensors[stem + '.weight'] = ('I8', [r, c // 2], w)
                    tensors[stem + '.scale'] = ('F8_E8M0', [r, c // 32], s)
                else:
                    w = bytes(rng.choice([x for x in range(256) if (x & 127) != 127]) for _ in range(r * c))
                    s = bytes(rng.randrange(118, 131) for _ in range(-(-r // 32) * -(-c // 32)))
                    tensors[stem + '.weight'] = ('F8_E4M3', [r, c], w)
                    tensors[stem + '.scale'] = ('F8_E8M0', [-(-r // 32), -(-c // 32)], s)
                truth[(layer, e, mat)] = (w, s, r, c)
        shard = f'model-{layer:05d}.safetensors'
        write_safetensors(os.path.join(root, shard), tensors)
        for n in tensors:
            weight_map[n] = shard
    with open(os.path.join(root, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': weight_map}, f)
    with open(os.path.join(root, 'config.json'), 'w') as f:
        f.write('{}')
    return truth


def py_values(w, s, r, c, shared):
    vals = []
    for i in range(r):
        for j in range(c):
            if shared:
                sc = math.ldexp(1, s[(i // 32) * (-(-c // 32)) + j // 32] - 127)
                vals.append(fp8_value(w[i * c + j]) * sc)
            else:
                b = w[i * (c // 2) + j // 2]
                code = (b >> 4) if j & 1 else (b & 15)
                vals.append(FP4[code] * math.ldexp(1, s[i * (c // 32) + j // 32] - 127))
    return vals


def tree_digest(root):
    h = hashlib.sha256()
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        st = os.stat(p)
        h.update(name.encode() + str(st.st_size).encode() + str(st.st_mtime_ns).encode())
        with open(p, 'rb') as f:
            h.update(f.read())
    return h.hexdigest()


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()
        cls.tmp = tempfile.mkdtemp(dir=BUILD)
        cls.model = os.path.join(cls.tmp, 'model')
        os.makedirs(cls.model)
        cls.truth = fake_model(cls.model)
        cls.before = tree_digest(cls.model)
        cls.plan = os.path.join(cls.tmp, 'plan.tsv')
        planner = os.path.join(ROOT, 'probe_plan.py')
        subprocess.check_call([sys.executable, planner, '--model-dir', cls.model, '--out', cls.plan, '--layers', '0,1',
                               '--experts', '0,1,2,3', '--inter', '64', '--hidden', '256', '--n-layers', '2',
                               '--n-experts', '4', '--allow-unpinned'], stdout=subprocess.DEVNULL)
        cls.out = os.path.join(cls.tmp, 'probe.json')
        subprocess.check_call([BIN, '--plan', cls.plan, '--out', cls.out, '--samples', '8', '--subspace-rank', '32',
                               '--subspace-big', '64', '--threads', '2'], stderr=subprocess.DEVNULL)
        with open(cls.out) as f:
            cls.res = json.load(f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_inputs_unchanged(self):
        self.assertEqual(tree_digest(self.model), self.before)

    def test_fingerprints_match_independent_decoder(self):
        for L in self.res['layers']:
            for fpr in L['fingerprints']:
                for mat in ('w1', 'w3', 'w2'):
                    w, s, r, c = self.truth[(L['layer'], fpr['id'], mat)]
                    vals = py_values(w, s, r, c, fpr['id'] < 0)
                    self.assertAlmostEqual(fpr[mat + '_sum'], sum(vals), delta=1e-6 * max(1, sum(abs(v) for v in vals)))
                    self.assertAlmostEqual(fpr[mat + '_sumsq'], sum(v * v for v in vals), delta=1e-6 * sum(v * v for v in vals))

    def test_code_entropy_matches_python(self):
        hist = [0] * 16
        for (layer, e, mat), (w, s, r, c) in self.truth.items():
            if e >= 0:
                for b in w:
                    hist[b & 15] += 1
                    hist[b >> 4] += 1
        tot = sum(hist)
        h = -sum(x / tot * math.log2(x / tot) for x in hist if x)
        self.assertAlmostEqual(self.res['global_lossless']['all']['H_code_bits'], h, places=6)
        self.assertEqual(self.res['global_lossless']['all']['code_hist'], hist)
        self.assertEqual(self.res['bytes_read'], sum(len(w) + len(s) for w, s, _, _ in self.truth.values()))

    def test_planner_refusals(self):
        planner = os.path.join(ROOT, 'probe_plan.py')
        base = [sys.executable, planner, '--model-dir', self.model, '--layers', '0', '--experts', '0',
                '--inter', '64', '--hidden', '256', '--n-layers', '2', '--n-experts', '4']
        r = subprocess.run(base + ['--out', os.path.join(self.tmp, 'p.tsv')], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)  # pinned metadata digests do not match the fake model
        self.assertIn('unexpected', r.stderr)
        r = subprocess.run(base + ['--out', os.path.join(self.model, 'p.tsv'), '--allow-unpinned'], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('inside the model directory', r.stderr)
        r = subprocess.run(base[:-6] + ['--inter', '32', '--hidden', '256', '--n-layers', '2', '--n-experts', '4',
                                        '--out', os.path.join(self.tmp, 'p.tsv'), '--allow-unpinned'], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('expected', r.stderr)

    def test_probe_bounds(self):
        r = subprocess.run([BIN, '--plan', self.plan, '--out', os.path.join(self.tmp, 'x.json'), '--max-read-gib', '0.00001'],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('max-read-gib', r.stderr)
        bad = os.path.join(self.tmp, 'bad.tsv')
        with open(self.plan) as f, open(bad, 'w') as g:
            for line in f:
                if line.startswith('T\t0\t0\tw1\tweight'):
                    parts = line.split('\t')
                    parts[9] = str(int(parts[9]) - 1)
                    line = '\t'.join(parts)
                g.write(line)
        r = subprocess.run([BIN, '--plan', bad, '--out', os.path.join(self.tmp, 'y.json')], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_deadline_truncates_cleanly(self):
        out = os.path.join(self.tmp, 'dl.json')
        subprocess.check_call([BIN, '--plan', self.plan, '--out', out, '--deadline-s', '0'], stderr=subprocess.DEVNULL)
        with open(out) as f:
            d = json.load(f)
        self.assertTrue(d['truncated_by_deadline'])


# ----------------------------------------------------------------- route traces
def write_log(path, prompt, routes):
    with open(path, 'w') as f:
        f.write('load_s=1.0 prompt=' + ','.join(str(i) for i in range(prompt)) + ', greedy n=8\n')
        for pos, layers in enumerate(routes):
            for layer in range(40):
                sel = layers(layer)
                f.write(f'route {pos} {layer} ' + ' '.join(f'{e}@{w}' for e, w in sel) + '\n')


class RouteReuse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=BUILD if os.path.isdir(BUILD) else None)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_repeating_routes(self):
        # positions alternate between two disjoint expert sets: A B A B ...; prompt = 1 position (A)
        A = [(i, 0.25) for i in range(6)]
        B = [(i + 6, 0.25) for i in range(6)]
        routes = [(lambda layer, s=(A if p % 2 == 0 else B): s) for p in range(9)]
        log = os.path.join(self.tmp, 'a.log')
        write_log(log, 1, routes)
        tr = route_reuse.parse_log(log)
        self.assertEqual(tr['prompt_len'], 1)
        rd = route_reuse.reuse_distance(tr, [1, 2, 1 << 30])
        self.assertAlmostEqual(rd['compulsory_fraction'], 1 / 8)  # only B's first appearance is new
        self.assertAlmostEqual(rd['reuse_within']['2'], 7 / 8)
        wu = route_reuse.window_union(tr, [1, 2, 4])
        self.assertAlmostEqual(wu[1], 1.0)
        self.assertAlmostEqual(wu[2], 1.0)
        self.assertAlmostEqual(wu[4], 0.5)
        size = route_reuse.expert_bytes(4.25)
        # capacity of 480 experts holds A and B for all 40 layers: only B's first touch misses
        cap = 480 * size + 1
        self.assertAlmostEqual(route_reuse.simulate(tr, cap, 4.25, 'lru'), 240 * size / 8)
        self.assertAlmostEqual(route_reuse.simulate(tr, cap, 4.25, 'opt'), 240 * size / 8)
        # zero capacity misses every use
        self.assertAlmostEqual(route_reuse.simulate(tr, 0, 4.25, 'lru'), 240 * size)
        sk = route_reuse.weight_skew(tr)
        self.assertAlmostEqual(sk['mean_weight_share_by_rank'][0], 1 / 6)

    def test_opt_never_worse_than_lru(self):
        rng = random.Random(3)
        routes = []
        for p in range(30):
            sets = {layer: [(e, rng.random() + 0.01) for e in rng.sample(range(24), 6)] for layer in range(40)}
            routes.append(lambda layer, s=sets: s[layer])
        log = os.path.join(self.tmp, 'r.log')
        write_log(log, 5, routes)
        tr = route_reuse.parse_log(log)
        for slots in (0, 100, 300, 600):
            cap = slots * route_reuse.expert_bytes(2.0) + 1
            self.assertLessEqual(route_reuse.simulate(tr, cap, 2.0, 'opt'), route_reuse.simulate(tr, cap, 2.0, 'lru') + 1e-6)


class BreakEven(unittest.TestCase):
    def test_constants(self):
        import breakeven as b
        self.assertEqual(b.W_PER_EXPERT * 4.25 / 8, b.NATIVE_BYTES)
        self.assertAlmostEqual(b.ROUTED_STORE / 1e9, 288.78, places=2)
        out = subprocess.run([sys.executable, os.path.join(ROOT, 'breakeven.py')], capture_output=True, text=True, check=True).stdout
        self.assertIn('| both internal SSDs minus 20 GiB reserve | 158.9 | 2.34 |', out)
        self.assertIn('| 0.00 | 2.102 | 0.476 | 1.487 | 0.673 |', out)


if __name__ == '__main__':
    unittest.main()
