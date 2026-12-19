#!/usr/bin/env python3
"""Generate and check an offline-only safetensors fixture in probe/build."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
BINARY = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else ROOT / "build/probe"
SHARDS = [f"model-{i:05d}-of-00048.safetensors" for i in (3, 4)]
KEY = "layers.0.ffn.experts.0.w1.weight"
ARMS = {
    "native": (3, 17, False),
    "cb2": (1, 11, False),
    "cb2-corrected": (1, 11, True),
    "cb3": (2, 15, False),
    "cb3-corrected": (2, 15, True),
    "int2": (4, 9, False),
    "int3": (5, 13, False),
    "mixed": (2, 15, True),
}


def make_fixture(path, damaged=None):
    rng = random.Random(1214)
    index = {"probe_fixture": "sol-packed-probe-v1", "weight_map": {}}
    headers = [{}, {}]
    payloads = [bytearray(), bytearray()]
    for layer, expert in [(0, 0), (39, 383)]:
        for role in (1, 2, 3):
            rows, cols = (96, 320) if role == 2 else (320, 96)
            for is_scale in (False, True):
                key = f"layers.{layer}.ffn.experts.{expert}.w{role}." + ("scale" if is_scale else "weight")
                shard = (layer + role + is_scale) % 2
                stored_cols = cols // (32 if is_scale else 2)
                dtype = ("F8_E8M0" if role != 2 else "U8") if is_scale else "I8"
                data = (
                    bytes(rng.randrange(118, 125) for _ in range(rows * stored_cols))
                    if is_scale
                    else rng.randbytes(rows * stored_cols)
                )
                if damaged == "bad_scale" and key == KEY.replace(".weight", ".scale"):
                    data = b"\xff" + data[1:]
                start = len(payloads[shard])
                payloads[shard].extend(data)
                index["weight_map"][key] = SHARDS[shard]
                headers[shard][key] = {
                    "dtype": dtype,
                    "shape": [rows, stored_cols],
                    "data_offsets": [start, start + len(data)],
                }
                if key == KEY:
                    if damaged == "shape":
                        headers[shard][key]["shape"][1] += 1
                    elif damaged == "dtype":
                        headers[shard][key]["dtype"] = "U8"
                    elif damaged == "offset":
                        headers[shard][key]["data_offsets"][0] = -1
                    elif damaged == "traversal":
                        index["weight_map"][key] = "../" + SHARDS[shard]
    if damaged == "marker":
        del index["probe_fixture"]
    index_bytes = json.dumps(index).encode()
    (path / "model.safetensors.index.json").write_bytes(index_bytes)
    metadata_bytes = len(index_bytes)
    for name, header, data in zip(SHARDS, headers, payloads):
        encoded = json.dumps(header).encode()
        padded = encoded + b" " * (-len(encoded) % 8)
        (path / name).write_bytes(struct.pack("<Q", len(padded)) + padded + data)
        metadata_bytes += 8 + len(padded)
    return metadata_bytes


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="mock-test-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.metadata_bytes = make_fixture(self.directory)

    def run_probe(self, *args, mode="--mock"):
        cmd = [BINARY, mode, self.directory, *args]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        records = [json.loads(line) for line in result.stdout.splitlines()]
        return result, records

    def test_all_formats_and_physical_read_accounting(self):
        input_files = {p.name: p.read_bytes() for p in self.directory.iterdir()}
        result, events = self.run_probe("--sample", "0:0", "--sample", "39:383")
        self.assertEqual(result.returncode, 0, result.stderr)
        setup, summary = events[0], events[-1]
        self.assertEqual(setup["weights"], "synthetic_mock_safetensors")
        self.assertEqual(setup["shards_opened"], 2)
        self.assertEqual(setup["metadata_reads"], {"requests": 5, "pread_calls": 5, "bytes": self.metadata_bytes})
        self.assertIsNone(setup["metadata_process_disk_read_bytes_delta"])
        self.assertEqual(summary["matrix_count"], 6)
        self.assertEqual(summary["format_record_count"], 48)
        groups = 96 * 320 // 32
        self.assertEqual(summary["checkpoint_payload_reads"], {
            "requests": 12, "pread_calls": 12, "bytes": 6 * groups * 17,
        })
        self.assertTrue(summary["parity_pass"])
        sources = [e for e in events if e["event"] == "source_read"]
        self.assertEqual(len(sources), 6)
        for event in sources:
            self.assertEqual(event["weight_bytes"], 16 * groups)
            self.assertEqual(event["scale_bytes"], groups)
            self.assertEqual(event["payload_reads"], {"requests": 2, "pread_calls": 2, "bytes": 17 * groups})
        for event in (e for e in events if e["event"] == "format"):
            arm = event["arm"]
            fmt, size, correction = ARMS[arm]
            if arm == "mixed" and event["role"] == "w2":
                fmt, size, correction = ARMS["native"]
            self.assertEqual(event["format_id"], fmt)
            self.assertEqual(event["correction_enabled"], correction)
            sizes = event["bytes"]
            self.assertEqual(sizes["packed_payload"], groups * size)
            self.assertEqual(sizes["packed_file"], sizes["packed_payload"] + 64)
            self.assertEqual(sizes["packed_payload"], sizes["codes"] + sizes["codebook_metadata"] + sizes["scales"])
            self.assertEqual(sizes["native_source_shared"], groups * 17)
            self.assertEqual(sizes["checkpoint_read_bytes_during_arm"], 0)
            self.assertEqual(sizes["packed_file_read_bytes"], 0)
            self.assertIsNone(event["seconds"]["metal"])
            self.assertTrue(event["parity_pass"])
            (profile,) = event["activations"]
            self.assertEqual(profile["source"], "synthetic_mt19937")
            self.assertEqual(profile["route_weight"], 1)
            quality = profile["packed_fp64_vs_native_raw_fp64"]["relative_l2"]
            if fmt == 3:
                self.assertLess(quality, 1e-12)
            else:
                self.assertGreater(quality, 0)
            self.assertLess(profile["packed_cpu_vs_packed_fp64"]["relative_l2"], 2e-5)
        self.assertEqual(input_files, {p.name: p.read_bytes() for p in self.directory.iterdir()})

    def test_external_activations_match_roles_and_zero_norm(self):
        activations = self.directory / "input.json"
        activations.write_text(json.dumps({"gate_up": [0] * 96, "down": [0.25] * 320}))
        result, events = self.run_probe("--sample", "0:0", "--format", "native", "--activations", activations)
        self.assertEqual(result.returncode, 0, result.stderr)
        for event in (e for e in events if e["event"] == "format"):
            synthetic, external = event["activations"]
            self.assertEqual(synthetic["source"], "synthetic_mt19937")
            self.assertEqual(external["source"], "externally_supplied")
            error = external["packed_fp64_vs_native_raw_fp64"]
            self.assertEqual(error["max_abs"], 0)
            if event["role"] == "w2":
                self.assertGreater(error["reference_l2"], 0)
            else:
                self.assertEqual(error["reference_l2"], 0)
                self.assertIsNone(error["relative_l2"])

    def test_rejects_bad_external_vectors_before_checkpoint_setup(self):
        activations = self.directory / "input.json"
        for gate in ([0] * 95, ["0"] * 96, [1e39] * 96, None):
            with self.subTest(gate=type(gate)):
                activations.write_text(json.dumps({"gate_up": gate, "down": [0.25] * 320}))
                result, events = self.run_probe("--sample", "0:0", "--activations", activations)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(events)

    def test_fail_closed_for_bad_checkpoint_metadata(self):
        for damage in ("shape", "dtype", "offset", "traversal", "marker"):
            with self.subTest(damage=damage):
                make_fixture(self.directory, damaged=damage)
                result, events = self.run_probe("--sample", "0:0")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(events)
                self.assertEqual(json.loads(result.stderr)["event"], "error")

    def test_nonfinite_native_scale_never_produces_a_partial_json_record(self):
        make_fixture(self.directory, damaged="bad_scale")
        result, events = self.run_probe("--sample", "0:0")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual([e["event"] for e in events], ["setup", "source_read"])
        self.assertIn("invalid native E8M0 weight scale", result.stderr)

    def test_shard_symlink_rejected(self):
        path = self.directory / SHARDS[0]
        backing = self.directory / "backing"
        path.rename(backing)
        path.symlink_to(backing.name)
        result, events = self.run_probe("--sample", "0:0")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(events)

    def test_coordinator_deadline_required_before_checkpoint_access(self):
        # Both runs must fail during argument validation, before opening the directory.
        self.directory.rename(self.directory.with_name(self.directory.name + "-renamed"))
        new_path = self.directory.with_name(self.directory.name + "-renamed")
        self.addCleanup(new_path.rename, self.directory)
        for extra, message in [
            ((), "requires a coordinator deadline"),
            (("--coordinator-deadline", "1"), "coordinator deadline expired"),
        ]:
            result, events = self.run_probe("--sample", "0:0", *extra, mode="--checkpoint")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(message, result.stderr)
            self.assertFalse(events)

    def test_sample_and_format_bounds(self):
        cases = (
            ("--sample", "40:0"), ("--sample", "0:384"), ("--sample", "0:0", "--sample", "0:0"),
            ("--sample", "0:0", "--sample", "0:1", "--sample", "0:2", "--sample", "0:3", "--sample", "0:4"),
            ("--sample", "0:0", "--format", "other"),
            ("--sample", "0:0", "--format", "native", "--format", "native"),
            ("--sample", "0:0", "--metal-repeats", "1"),
        )
        for args in cases:
            with self.subTest(args=args):
                result, events = self.run_probe(*args)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(events)


if __name__ == "__main__":
    os.environ.setdefault("LC_ALL", "C")
    unittest.main()
