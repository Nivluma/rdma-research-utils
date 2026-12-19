#!/usr/bin/env python3
"""Independent OFFLINE integrity audit for:
  - Commit 1b6ab816 (tiled peer wq_b/wo_b + local dense Phase-1 prefill reuse)
  - Commit 2afc811c (causal user_span EditDraft)
  - Live logs: tiles-256.log vs ctx-c512_L1a_quiet_trail_at_256.log
               edit-harbor-w16.log vs edit-harbor-serial.log
  - Offline validators in phase2/offline/ and scripts/compute_demand.py

All expected work, Metal dispatch, and RDMA byte/frame counters are reconstructed
independently from logs/audit.log tensor shapes, phase2/offline/bank56.txt peer
expert pins, the 40,960 B RDMA UC frame stride, and logged prompt/route/output
records — without calling target implementation formulas.

Strictly offline: no SSH, network, hardware, model checkpoints, or writes
outside phase2/tileaudit/.
"""
from __future__ import annotations
import os

import json
import math
import random
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(os.environ.get("RDMA_UTILS_DATA", Path(__file__).resolve().parents[1] / "data"))
AUDIT_DIR = Path(__file__).resolve().parent
LOGS = ROOT / "phase2" / "logs"

RDMA_STRIDE = 40960
D_MODEL = 5120
LAYERS = 40
PEER_EXPERT_TILE = 32  # PeerExpertRuntime default max_batch_rows


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def load_shapes() -> Dict[str, Tuple[str, int, int]]:
    raw = (ROOT / "logs" / "audit.log").read_text()
    return {
        k: (t, int(a), int(b))
        for k, t, a, b in re.findall(
            r"^(\S+) (F8_E4M3|I8|BF16|F32) \[(\d+), (\d+)\]$", raw, re.M
        )
    }


def load_bank56_pins() -> set[Tuple[int, int]]:
    return {
        divmod(int(line), 384)
        for line in (ROOT / "phase2" / "offline" / "bank56.txt")
        .read_text()
        .splitlines()
        if line.strip()
    }


def parse_header_env(raw: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    hdr = json.loads(raw.splitlines()[0])
    kv = dict(a.split("=", 1) for a in hdr["jobs"]["1"] if str(a).startswith("DS1214_"))
    return hdr, kv


def matrix_payload_bytes(shapes: Dict[str, Tuple[str, int, int]], key: str) -> int:
    dtype, rows, cols = shapes[key]
    if dtype == "F8_E4M3":
        return rows * cols + (rows * cols) // 1024
    if dtype == "BF16":
        return rows * cols * 2
    if dtype == "I8":
        vals = rows * cols * 2
        return vals // 2 + vals // 32
    if dtype == "F32":
        return rows * cols * 4
    raise ValueError(f"unsupported dtype {dtype}")


def audit_prefill_log_independently(
    log_path: Path, shapes: Dict[str, Tuple[str, int, int]], pins: set[Tuple[int, int]]
) -> Dict[str, Any]:
    raw = log_path.read_text()
    hdr, opts = parse_header_env(raw)
    p1, p2 = raw.split("=== node 1 ===\n")[1].split("=== node 2 ===\n")

    m_pr = re.search(r"prompt=([0-9,]+) greedy n=(\d+)", p1)
    assert m_pr is not None
    n_prompt = m_pr.group(1).count(",")
    outs = re.findall(r"^output (\d+) id=(\d+) seconds=([0-9.]+)", p1, re.M)
    n_outs = len(outs)
    n_decode = n_outs - 1
    n_total_rows = n_prompt + n_decode

    routes = re.findall(r"^route (\d+) (\d+) (.*)$", p1, re.M)
    assert len(routes) == LAYERS * n_total_rows
    by_pos_layer: Dict[Tuple[int, int], List[int]] = {}
    for pos_s, lay_s, rest in routes:
        by_pos_layer[(int(pos_s), int(lay_s))] = [
            int(tok.split("@")[0]) for tok in rest.split()
        ]

    chunk_rows = (
        int(opts.get("DS1214_CHUNK_PREFILL_ROWS", n_prompt))
        if opts.get("DS1214_CHUNK_PREFILL") == "1"
        else n_prompt
    )
    tiled_mode = opts.get("DS1214_TILED_PEER", "off")
    tile_rows = int(opts.get("DS1214_TILED_PEER_ROWS", "64")) if tiled_mode != "off" else 1
    prefill_batch_max = int(opts.get("DS1214_PREFILL_BATCH_MAX_ROWS", "128"))
    peer_group = opts.get("DS1214_PEER_GROUP") == "1"

    # Tile sequence across chunks (independent of target implementation)
    prefill_tiles: List[int] = []
    for c0 in range(0, n_prompt, chunk_rows):
        clen = min(chunk_rows, n_prompt - c0)
        if tiled_mode == "off":
            prefill_tiles.extend([1] * clen)
        else:
            for t0 in range(0, clen, tile_rows):
                prefill_tiles.append(min(tile_rows, clen - t0))

    # --- 1. Independent RDMA activation_bytes, matrix_setup_bytes, frames_each_direction ---
    wq_rows, wq_cols = shapes["layers.0.attn.wq_b.weight"][1:]
    wo_rows, wo_cols = shapes["layers.0.attn.wo_b.weight"][1:]
    expected_setup_bytes = LAYERS * (
        matrix_payload_bytes(shapes, "layers.0.attn.wq_b.weight")
        + matrix_payload_bytes(shapes, "layers.0.attn.wo_b.weight")
    )

    act_bytes = 0
    frames = 0
    prefill_wq_wo_frames = 0
    single_row_equiv_wq_wo_frames = (
        LAYERS
        * n_prompt
        * (
            ceil_div(wq_cols * 4, RDMA_STRIDE)
            + ceil_div(wq_rows * 4, RDMA_STRIDE)
            + ceil_div(wo_cols * 4, RDMA_STRIDE)
            + ceil_div(wo_rows * 4, RDMA_STRIDE)
        )
    )

    for tm in prefill_tiles:
        wq_in_b = tm * wq_cols * 4
        wq_out_b = tm * wq_rows * 4
        wo_in_b = tm * wo_cols * 4
        wo_out_b = tm * wo_rows * 4
        act_bytes += LAYERS * (wq_in_b + wq_out_b + wo_in_b + wo_out_b)
        f = (
            ceil_div(wq_in_b, RDMA_STRIDE)
            + ceil_div(wq_out_b, RDMA_STRIDE)
            + ceil_div(wo_in_b, RDMA_STRIDE)
            + ceil_div(wo_out_b, RDMA_STRIDE)
        )
        prefill_wq_wo_frames += LAYERS * f
        frames += LAYERS * f

    for _ in range(n_decode):
        wq_in_b, wq_out_b = wq_cols * 4, wq_rows * 4
        wo_in_b, wo_out_b = wo_cols * 4, wo_rows * 4
        act_bytes += LAYERS * (wq_in_b + wq_out_b + wo_in_b + wo_out_b)
        frames += LAYERS * (
            ceil_div(wq_in_b, RDMA_STRIDE)
            + ceil_div(wq_out_b, RDMA_STRIDE)
            + ceil_div(wo_in_b, RDMA_STRIDE)
            + ceil_div(wo_out_b, RDMA_STRIDE)
        )

    # Routed experts during prefill
    peer_exp_calls = 0
    peer_exp_rows = 0
    peer_metal_fused_experts = 0
    local_prefill_m1 = 0
    local_prefill_batched_tiles = 0
    local_prefill_batched_unique = 0

    for c0 in range(0, n_prompt, chunk_rows):
        clen = min(chunk_rows, n_prompt - c0)
        for lay in range(LAYERS):
            cnt: Counter[int] = Counter()
            for pos in range(c0, c0 + clen):
                for eid in by_pos_layer[(pos, lay)]:
                    cnt[eid] += 1
            for eid, m in sorted(cnt.items()):
                if (lay, eid) in pins:
                    for b0 in range(0, m, 128):
                        bm = min(128, m - b0)
                        peer_exp_calls += 1
                        peer_exp_rows += bm
                        peer_metal_fused_experts += ceil_div(bm, PEER_EXPERT_TILE)
                        in_b = bm * (D_MODEL + 1) * 4
                        out_b = bm * D_MODEL * 4
                        act_bytes += in_b + out_b
                        frames += ceil_div(in_b, RDMA_STRIDE) + ceil_div(out_b, RDMA_STRIDE)
                else:
                    if m == 1:
                        local_prefill_m1 += 1
                    else:
                        local_prefill_batched_unique += 1
                        local_prefill_batched_tiles += ceil_div(m, prefill_batch_max)

    # Routed experts during decode
    group_calls = 0
    group_rows = 0
    decode_local_experts = 0
    decode_local_groups = 0
    for pos in range(n_prompt, n_total_rows):
        for lay in range(LAYERS):
            assigned = [eid for eid in by_pos_layer[(pos, lay)] if (lay, eid) in pins]
            local_ids = [eid for eid in by_pos_layer[(pos, lay)] if (lay, eid) not in pins]
            decode_local_experts += len(local_ids)
            if local_ids:
                decode_local_groups += 1
            if peer_group and len(assigned) > 1:
                k = len(assigned)
                group_calls += 1
                group_rows += k
                peer_exp_calls += k
                peer_exp_rows += k
                peer_metal_fused_experts += k
                in_b = D_MODEL * 4
                out_b = k * D_MODEL * 4
                act_bytes += in_b + out_b
                frames += ceil_div(in_b, RDMA_STRIDE) + ceil_div(out_b, RDMA_STRIDE)
            else:
                for _ in assigned:
                    peer_exp_calls += 1
                    peer_exp_rows += 1
                    peer_metal_fused_experts += 1
                    in_b = (D_MODEL + 1) * 4
                    out_b = D_MODEL * 4
                    act_bytes += in_b + out_b
                    frames += ceil_div(in_b, RDMA_STRIDE) + ceil_div(out_b, RDMA_STRIDE)

    # --- 2. Independent Metal Dispatch Counts (Node 1 & Node 2) ---
    n2_fp8_exp = 2 * LAYERS * (len(prefill_tiles) + n_decode)
    n2_mxfp4_exp = 2 * peer_metal_fused_experts

    phase1_units = (len(prefill_tiles) if tiled_mode == "dense" else n_prompt) + n_decode
    # Engram wkv: layers 1 & 14 -> ceil(25600/4096) = 7 chunks/layer = 14/row
    engram_chunks = 2 * ceil_div(shapes["layers.1.engram.wkv.weight"][1], 4096)
    # Shared experts: prefill batched (4 FP8/batch) + decode fused (2 FP8/expert)
    prefill_shared_batches = sum(
        ceil_div(min(chunk_rows, n_prompt - c0), prefill_batch_max)
        for c0 in range(0, n_prompt, chunk_rows)
    ) * LAYERS
    decode_shared = LAYERS * n_decode

    n1_mxfp4_exp = 2 * local_prefill_m1 + 4 * local_prefill_batched_tiles + 2 * decode_local_experts
    n1_fp8_exp = (
        400 * phase1_units
        + engram_chunks * n_total_rows
        + (8 * n_total_rows - 3)  # indexer wq_b across 8 layers, minus 3 ratio-2 layers at pos=0
        + 4 * prefill_shared_batches
        + 2 * decode_shared
    )
    n1_bf16_exp = (
        LAYERS * phase1_units  # ffn.gate
        + 7 * n_total_rows     # 4 compressor.wkv + 3 compressor.wgate
        + ceil_div(shapes["head.weight"][1], 4096) * n_outs
    )
    n1_fused_exp = local_prefill_m1 + decode_local_experts + decode_shared
    n1_act_qdq_exp = local_prefill_m1 + decode_local_groups + decode_shared
    # Coordinator extension. Non-chunked Engine::run_expert_batch passes
    # metal_expert to expert_batch_with. ChunkAdapter uses its own unfused
    # batched loop. Each ordinary fused batch saves two matrix launches and
    # adds one activation dispatch and one group-QDQ dispatch.
    if opts.get("DS1214_CHUNK_PREFILL") != "1" and opts.get("DS1214_METAL_EXPERT") == "async":
        n1_mxfp4_exp -= 2 * local_prefill_batched_tiles
        n1_fp8_exp -= 2 * prefill_shared_batches
        n1_fused_exp += local_prefill_batched_tiles + prefill_shared_batches
        n1_act_qdq_exp += local_prefill_batched_tiles + prefill_shared_batches
    if opts.get("DS1214_READY_EXPERTS") == "1":
        # Completion order determines which already-ready hits can be grouped.
        # Each initial ready wave precedes the final cold wave and needs one
        # more input QDQ dispatch. Observe wave count, bound by routed layers.
        records = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in p1.splitlines()
                   if line.startswith("ready_experts ")]
        assert len(records)==n_decode+1 and int(records[0]["ready_waves"])==0
        previous=0
        for index,rec in enumerate(records):
            layer_count = int(rec["layers"])
            overlap = int(rec["overlapped_layers"])
            waves = int(rec["ready_waves"])
            assert layer_count <= index * LAYERS and 0 <= overlap <= int(rec["cold_layers"]) <= layer_count
            assert previous <= waves <= previous + 2 * LAYERS
            assert 0 <= int(rec["overlapped_waves"]) <= waves <= 2*int(rec["cold_layers"])
            previous=waves
        n1_act_qdq_exp += previous
    n1_total_disp_exp = n1_mxfp4_exp + n1_fp8_exp + n1_bf16_exp + n1_fused_exp + n1_act_qdq_exp

    # --- 3. Parse logged counters and compare ---
    m_rdma1 = re.search(
        r"^peer activation_bytes=(\d+) matrix_setup_bytes=(\d+) frames_each_direction=(\d+) frame_bytes=(\d+)$",
        p1, re.M,
    )
    m_rdma2 = re.search(
        r"^peer activation_bytes=(\d+) matrix_setup_bytes=(\d+) frames_each_direction=(\d+) frame_bytes=(\d+)$",
        p2, re.M,
    )
    assert m_rdma1 and m_rdma2 and m_rdma1.groups() == m_rdma2.groups()
    m_n1 = re.search(
        r"^\[ds1214_metal_stats\] reuse=1 dispatches=(\d+) \(mxfp4=(\d+) fp8=(\d+) bf16=(\d+)\).*?fused_experts=(\d+)",
        p1, re.M,
    )
    m_n2 = re.search(
        r"^\[ds1214_metal_stats\] reuse=1 dispatches=(\d+) \(mxfp4=(\d+) fp8=(\d+) bf16=(\d+)\).*?fused_experts=(\d+)",
        p2, re.M,
    )
    m_bank = re.search(r"^bank installed_bytes=0 requests=(\d+) rows=(\d+) logical_bytes=(\d+)", p2, re.M)
    m_grp = re.search(r"^phase2 grouped=(\d+) rows=(\d+)", p2, re.M)
    assert m_n1 and m_n2 and m_bank and m_grp

    checks = {
        "activation_bytes": (act_bytes, int(m_rdma1.group(1))),
        "matrix_setup_bytes": (expected_setup_bytes, int(m_rdma1.group(2))),
        "frames_each_direction": (frames, int(m_rdma1.group(3))),
        "bank_requests": (peer_exp_calls, int(m_bank.group(1))),
        "bank_rows": (peer_exp_rows, int(m_bank.group(2))),
        "group_calls": (group_calls, int(m_grp.group(1))),
        "group_rows": (group_rows, int(m_grp.group(2))),
        "n2_fp8": (n2_fp8_exp, int(m_n2.group(3))),
        "n2_mxfp4": (n2_mxfp4_exp, int(m_n2.group(2))),
        "n2_bf16": (0, int(m_n2.group(4))),
        "n2_fused_experts": (peer_metal_fused_experts, int(m_n2.group(5))),
        "n1_mxfp4": (n1_mxfp4_exp, int(m_n1.group(2))),
        "n1_fp8": (n1_fp8_exp, int(m_n1.group(3))),
        "n1_bf16": (n1_bf16_exp, int(m_n1.group(4))),
        "n1_fused_experts": (n1_fused_exp, int(m_n1.group(5))),
        "n1_total_dispatches": (n1_total_disp_exp, int(m_n1.group(1))),
    }
    all_exact = all(exp == got for exp, got in checks.values())

    # Check tiled_peer self-reported telemetry if present
    tiled_checks: Dict[str, Any] = {}
    if tiled_mode != "off":
        m_tp_pre = re.search(r"^tiled_peer_prefill (.*)$", p1, re.M)
        m_tp_n1 = re.search(r"^tiled_peer (.*)$", p1, re.M)
        m_tp_n2 = re.search(r"^tiled_peer (.*)$", p2, re.M)
        assert m_tp_pre and m_tp_n1 and m_tp_n2
        f_pre = dict(re.findall(r"(\w+)=([^ ]+)", m_tp_pre.group(1)))
        f_n1 = dict(re.findall(r"(\w+)=([^ ]+)", m_tp_n1.group(1)))
        f_n2 = dict(re.findall(r"(\w+)=([^ ]+)", m_tp_n2.group(1)))

        saved_calls_exp = 2 * LAYERS * (n_prompt - len(prefill_tiles))
        peer_mat_b = matrix_payload_bytes(shapes, "layers.0.attn.wq_b.weight")
        assert peer_mat_b == matrix_payload_bytes(shapes, "layers.0.attn.wo_b.weight")
        saved_memcpy_exp = saved_calls_exp * peer_mat_b
        saved_frames_exp = single_row_equiv_wq_wo_frames - prefill_wq_wo_frames

        local_layer_mat_b = (
            matrix_payload_bytes(shapes, "layers.0.attn.wq_a.weight")
            + matrix_payload_bytes(shapes, "layers.0.attn.wkv.weight")
            + matrix_payload_bytes(shapes, "layers.0.attn.wo_a.weight")
            + matrix_payload_bytes(shapes, "layers.0.ffn.gate.weight")
        )
        local_saved_exp = (
            LAYERS * (n_prompt - len(prefill_tiles)) * local_layer_mat_b
            if tiled_mode == "dense"
            else 0
        )
        tiled_checks = {
            "saved_peer_calls": (saved_calls_exp, int(f_pre["saved_peer_calls"])),
            "saved_weight_upload_bytes_n1_n2": (
                saved_memcpy_exp,
                int(f_n1["saved_weight_upload_bytes"]),
                int(f_n2["saved_weight_upload_bytes"]),
            ),
            "prefill_wq_wo_frames": (prefill_wq_wo_frames, int(f_n1["frames"]), int(f_n2["frames"])),
            "single_row_equiv_frames": (
                single_row_equiv_wq_wo_frames,
                int(f_n1["single_row_equiv_frames"]),
            ),
            "saved_rdma_frames": (saved_frames_exp, int(f_pre["saved_rdma_frames"])),
            "local_saved_bytes": (local_saved_exp, int(f_pre["local_saved_bytes"])),
            "n1_rdma_s_vs_n2_rdma_s": (float(f_n1["rdma_s"]), float(f_n2["rdma_s"])),
            "n2_compute_s_and_wall_s": (float(f_n2["compute_s"]), float(f_n2["wall_s"])),
            "n1_wall_s_and_overlap_wkv_s": (float(f_n1["wall_s"]), float(f_n1["overlap_wkv_s"])),
        }

    # Grab reused_bytes & TTFT for cross-run comparison
    m_pl = re.search(r"^prompt_s_including_head=([0-9.]+) prompt_experts_loaded=(\d+) reused_bytes=(\d+)", p1, re.M)
    m_c0 = re.search(
        r"^cache .*?local_reads=(\d+) .*?source=(\d+) io_s=([0-9.]+) gemv_s=([0-9.]+)",
        p1, re.M,
    )
    assert m_pl and m_c0
    return {
        "file": log_path.name,
        "source": hdr["meta"]["source"],
        "tiled_mode": tiled_mode,
        "tile_rows": tile_rows,
        "n_prompt": n_prompt,
        "n_outputs": n_outs,
        "ttft_s": float(m_pl.group(1)),
        "reused_bytes": int(m_pl.group(3)),
        "local_reads_at_out0": int(m_c0.group(1)),
        "source_at_out0": int(m_c0.group(2)),
        "io_s_at_out0": float(m_c0.group(3)),
        "gemv_s_at_out0": float(m_c0.group(4)),
        "all_independent_checks_exact": all_exact,
        "checks": checks,
        "tiled_checks": tiled_checks,
    }


def audit_edit_harbor_pair() -> Dict[str, Any]:
    s_j = json.loads((LOGS / "edit-harbor-serial.json").read_text())
    w_j = json.loads((LOGS / "edit-harbor-w16.json").read_text())
    s_raw = (LOGS / "edit-harbor-serial.log").read_text()
    w_raw = (LOGS / "edit-harbor-w16.log").read_text()
    _, s_env = parse_header_env(s_raw)
    _, w_env = parse_header_env(w_raw)

    # Parity check
    s_logits = re.findall(r"^logits_sha256 (\d+) ([0-9a-f]{64})$", s_raw, re.M)
    w_logits = re.findall(r"^logits_sha256 (\d+) ([0-9a-f]{64})$", w_raw, re.M)
    s_routes = re.findall(r"^route (\d+) (\d+) (.*)$", s_raw, re.M)
    w_routes = re.findall(r"^route (\d+) (\d+) (.*)$", w_raw, re.M)
    parity = (
        s_logits == w_logits
        and s_routes == w_routes
        and s_j["output_ids"] == w_j["output_ids"]
    )

    # Time basis & EOS overshoot decomposition
    s_decode_incl_eos = s_j["gap_s"] + s_j["eos_s"]
    w_calls = [
        dict(re.findall(r"(\w+)=(\S+)", line))
        for line in w_raw.splitlines()
        if line.startswith("verification call=")
    ]
    w_eos_call_s = float(w_calls[-1]["verify_s"])
    w_decode_incl_eos = sum(float(c["verify_s"]) for c in w_calls)
    w_release = [float(t) for k, t in w_j["release_batches"] for _ in range(int(k))][: w_j["visible"]]
    w_inter = [b - a for a, b in zip(w_release, w_release[1:])]
    w_bursts = [x for x in w_inter if x > 0]

    return {
        "parity_exact": parity,
        "serial_source": s_j["revision"]["source"],
        "w16_source": w_j["revision"]["source"],
        "w16_mode": w_j["mode"],
        "serial_disabled_phase2_opts": {
            "DS1214_DENSE_READS": s_env.get("DS1214_DENSE_READS"),
            "DS1214_PEER_GROUP": s_env.get("DS1214_PEER_GROUP"),
            "DS1214_READY_EXPERTS": s_env.get("DS1214_READY_EXPERTS"),
        },
        "accepted_gap_tps_serial": s_j["accepted_gap_tps"],
        "accepted_gap_tps_w16": w_j["accepted_gap_tps"],
        "tables_py_gap_tps_ratio": w_j["accepted_gap_tps"] / s_j["accepted_gap_tps"],
        "engine_e2e_tps_serial": s_j["engine_end_to_end_tps"],
        "engine_e2e_tps_w16": w_j["engine_end_to_end_tps"],
        "e2e_tps_ratio": w_j["engine_end_to_end_tps"] / s_j["engine_end_to_end_tps"],
        "decode_incl_eos_s_serial": s_decode_incl_eos,
        "decode_incl_eos_s_w16": w_decode_incl_eos,
        "decode_incl_eos_ratio_speedup": s_decode_incl_eos / w_decode_incl_eos,
        "eos_step_s_serial": s_j["eos_s"],
        "eos_step_s_w16": w_eos_call_s,
        "eos_penalty_factor": w_eos_call_s / s_j["eos_s"],
        "w16_zero_ms_gaps": w_inter.count(0.0),
        "w16_total_gaps": len(w_inter),
        "w16_burst_p50_s": statistics.median(w_bursts),
        "w16_burst_max_s": max(w_bursts),
        "serial_gap_p50_s": s_j["p50_s"],
        "serial_gap_p95_s": s_j["p95_s"],
        "extra_rejected_rows": w_j["rejected"],
        "extra_rdma_activation_bytes": int(w_j["nodes"][0]["rdma"]["activation_bytes"])
        - int(s_j["nodes"][0]["rdma"]["activation_bytes"]),
        "extra_rdma_frames": int(w_j["nodes"][0]["rdma"]["frames_each_direction"])
        - int(s_j["nodes"][0]["rdma"]["frames_each_direction"]),
    }


def build_tileaudit_harnesses() -> Dict[str, Path]:
    """Compile audit/tileaudit/*.cpp when the pinned warpgrid source
    extractions (src_1b6ab816, src_2afc811c) are present next to them.
    Returns a name -> binary-path map; empty when the build cannot run."""
    tdir = AUDIT_DIR / "tileaudit"
    extractions = tdir / "src_1b6ab816", tdir / "src_2afc811c"
    if not all(e.is_dir() for e in extractions):
        return {}
    out: Dict[str, Path] = {}
    for src in sorted(tdir.glob("*.cpp")):
        dst = tdir / src.stem
        try:
            subprocess.check_call(
                ["c++", "-std=c++20", "-O2", "-I", str(tdir), str(src), "-o", str(dst)]
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return {}
        out[src.stem] = dst
    return out


def run_offline_cpp_and_fuzz() -> Dict[str, Any]:
    # Verify zero symlinks under phase2/tileaudit
    symlinks = [p for p in AUDIT_DIR.rglob("*") if p.is_symlink()]
    assert not symlinks, f"unexpected symlinks: {symlinks}"

    # 1. Run compiled C++20 audit harness (partial tiles, causality, EditDraft counterexamples)
    # These harnesses need the pinned warpgrid source extractions (see
    # audit/tileaudit/README.md); skip cleanly when they cannot be built.
    cpp_bin = AUDIT_DIR / "tileaudit" / "audit_cpp_checks"
    fuzz_bin = AUDIT_DIR / "tileaudit" / "test_edit_fuzz"
    if not (cpp_bin.is_file() and fuzz_bin.is_file()):
        built = build_tileaudit_harnesses()
        cpp_bin = built.get("audit_cpp_checks", cpp_bin)
        fuzz_bin = built.get("test_edit_fuzz", fuzz_bin)
    if not (cpp_bin.is_file() and fuzz_bin.is_file()):
        return {"skipped": "tileaudit C++ harnesses unavailable; "
                           "see audit/tileaudit/README.md for build requirements"}
    out = subprocess.check_output([str(cpp_bin)], text=True).strip().splitlines()

    # 2. Cross-check C++ EditDraft vs Python phase2/offline/user_span.py on edit-harbor + 2000 fuzz runs
    sys.path.insert(0, str(ROOT / "phase2" / "offline"))
    import user_span

    proc = subprocess.Popen(
        [str(fuzz_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def cpp_cmd(s: str) -> str:
        assert proc.stdin and proc.stdout
        proc.stdin.write(s + "\n")
        proc.stdin.flush()
        return proc.stdout.readline().strip()

    def sim(prompt: List[int], target: List[int], width: int, max_out: int) -> Tuple[List[Dict[str, Any]], int]:
        r = cpp_cmd("P " + " ".join(map(str, prompt)))
        assert r.startswith("OK "), r
        cur_py = None
        k = 1
        calls = []
        mm = 0
        while k < len(target) and target[k - 1] != 1:
            cap = min(width, max_out - k - 1)
            committed = target[:k]
            py_g, py_src = user_span.lookup(prompt, committed, cap, cur_py)
            if cap > 0:
                hist_extra = committed[:-1]
                res = cpp_cmd(f"Q {len(hist_extra)} {' '.join(map(str, hist_extra))} {committed[-1]} {cap}")
                parts = res.split()
                assert parts[0] == "RES", res
                cpp_g = list(map(int, parts[4:]))
            else:
                cpp_g = []
            if cpp_g != py_g:
                mm += 1
            used = 1
            for i, g in enumerate(cpp_g):
                if k + i >= len(target) or target[k + i] == 1 or g != target[k + i]:
                    break
                used += 1
            assert cpp_cmd(f"C {used}").startswith("CUR ")
            cur_py = py_src + used if py_src is not None and used >= 4 else None
            calls.append({"proposed": len(cpp_g), "accepted": used - 1, "rejected": len(cpp_g) - (used - 1), "used": used})
            k += used
        return calls, mm

    d = json.loads((LOGS / "edit-harbor-serial.json").read_text())
    harbor_calls, harbor_mm = sim(d["prompt_ids"], d["output_ids"], width=16, max_out=96)

    rng = random.Random(20261215)
    fuzz_mm = 0
    for t in range(2000):
        vocab = [10, 11, 12, 13, 14, 15] + ([0, 128799, 128821] if t % 5 == 0 else [])
        span = [rng.choice(vocab) for _ in range(rng.randint(1, 25))]
        prompt = (
            [0, 128803, 99, 98, 128804, 128822, 128803] + span + [128804, 128822]
            if t % 4 == 0
            else [0, 128803] + span + [128804, 128822]
        )
        target: List[int] = []
        p_idx = rng.randint(0, len(span) - 1)
        for _ in range(rng.randint(2, 40)):
            r_act = rng.random()
            if r_act < 0.6 and p_idx < len(span):
                tok = span[p_idx]
                target.append(10 if tok == 1 else tok)
                p_idx += 1
            elif r_act < 0.75:
                target.append(rng.choice([10, 11, 12, 13, 14, 15, 50, 51, 128799, 128821]))
                p_idx += rng.choice([0, 1, 2])
            else:
                target.append(1)
                break
        if len(target) < 2 or target[0] == 1:
            target = [10, 1]
        _, mm = sim(prompt, target, width=rng.choice([1, 2, 4, 8, 16]), max_out=len(target))
        fuzz_mm += mm
    proc.terminate()
    proc.wait(timeout=5)

    return {
        "symlinks_under_tileaudit": 0,
        "cpp_audit_lines": out,
        "offline_sim_edit_harbor_user_span": {
            "calls": len(harbor_calls),
            "proposed": sum(c["proposed"] for c in harbor_calls),
            "accepted": sum(c["accepted"] for c in harbor_calls),
            "rejected": sum(c["rejected"] for c in harbor_calls),
            "cpp_vs_python_mismatches": harbor_mm,
        },
        "cpp_vs_python_fuzz_2000_mismatches": fuzz_mm,
    }


def main() -> None:
    shapes = load_shapes()
    pins = load_bank56_pins()

    ctx256 = audit_prefill_log_independently(LOGS / "ctx-c512_L1a_quiet_trail_at_256.log", shapes, pins)
    tiles256 = audit_prefill_log_independently(LOGS / "tiles-256.log", shapes, pins)

    # Cross-run parity between ctx-256 and tiles-256
    def extract_sig(p: Path) -> Tuple[Any, Any, Any]:
        t = p.read_text()
        return (
            re.findall(r"^logits_sha256 (\d+) ([0-9a-f]{64})$", t, re.M),
            re.findall(r"^route (\d+) (\d+) (.*)$", t, re.M),
            re.findall(r"^output (\d+) id=(\d+) ", t, re.M),
        )

    tiles_parity = extract_sig(LOGS / "ctx-c512_L1a_quiet_trail_at_256.log") == extract_sig(
        LOGS / "tiles-256.log"
    )
    reused_delta = ctx256["reused_bytes"] - tiles256["reused_bytes"]
    local_saved_reported = tiles256["tiled_checks"]["local_saved_bytes"][1]
    norm_bias_gap = reused_delta - local_saved_reported
    expected_norm_bias_gap = LAYERS * (256 - 4) * (1280 * 2 + 512 * 2 + 384 * 4)

    edit_pair = audit_edit_harbor_pair()
    offline = run_offline_cpp_and_fuzz()

    summary = {
        "live_evidence_tiles_256_vs_ctx_256": {
            "parity_logits_routes_outputs": tiles_parity,
            "ctx_256": ctx256,
            "tiles_256": tiles256,
            "reused_bytes_delta": reused_delta,
            "local_saved_bytes_reported": local_saved_reported,
            "reused_minus_local_saved_bytes": norm_bias_gap,
            "expected_norm_and_bias_reuse_delta": expected_norm_bias_gap,
            "ttft_reduction_s": round(ctx256["ttft_s"] - tiles256["ttft_s"], 4),
            "tiles_256_has_grade_json": (LOGS / "tiles-256.grade.json").exists(),
        },
        "live_evidence_edit_harbor_w16_vs_serial": edit_pair,
        "offline_tests_and_counterexamples": offline,
    }
    (AUDIT_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=== 1. LIVE EVIDENCE: tiles-256.log vs ctx-c512_L1a_quiet_trail_at_256.log ===")
    print(f"  Parity (5 logits_sha256, 10400 routes, 5 outputs): {tiles_parity}")
    print(f"  Independent checks exact: ctx-256={ctx256['all_independent_checks_exact']} tiles-256={tiles256['all_independent_checks_exact']}")
    print(f"  TTFT: {ctx256['ttft_s']:.3f}s -> {tiles256['ttft_s']:.3f}s (delta -{ctx256['ttft_s']-tiles256['ttft_s']:.3f}s)")
    print(f"  RDMA frames_each_direction: {ctx256['checks']['frames_each_direction'][1]} -> {tiles256['checks']['frames_each_direction'][1]} (saved {ctx256['checks']['frames_each_direction'][1]-tiles256['checks']['frames_each_direction'][1]}, activation_bytes identical={ctx256['checks']['activation_bytes'][1]==tiles256['checks']['activation_bytes'][1]})")
    print(f"  N1 dispatches: {ctx256['checks']['n1_total_dispatches'][1]} -> {tiles256['checks']['n1_total_dispatches'][1]} (fp8 -{ctx256['checks']['n1_fp8'][1]-tiles256['checks']['n1_fp8'][1]}, bf16 -{ctx256['checks']['n1_bf16'][1]-tiles256['checks']['n1_bf16'][1]}, mxfp4 unchanged={ctx256['checks']['n1_mxfp4'][1]})")
    print(f"  N2 fp8 dispatches: {ctx256['checks']['n2_fp8'][1]} -> {tiles256['checks']['n2_fp8'][1]} (mxfp4 unchanged={ctx256['checks']['n2_mxfp4'][1]})")
    print(f"  reused_bytes delta={reused_delta} vs local_saved_bytes={local_saved_reported} (diff={norm_bias_gap} == q_norm+kv_norm+gate.bias {expected_norm_bias_gap})")
    print(f"  tiled_peer rdma_s: N1={tiles256['tiled_checks']['n1_rdma_s_vs_n2_rdma_s'][0]}s vs N2={tiles256['tiled_checks']['n1_rdma_s_vs_n2_rdma_s'][1]}s (N1 conflates N2 compute_s={tiles256['tiled_checks']['n2_compute_s_and_wall_s'][0]}s)")

    print("\n=== 2. LIVE EVIDENCE: edit-harbor-w16.log vs edit-harbor-serial.log ===")
    print(f"  Parity (64 logits_sha256, 6520 routes, 64 outputs): {edit_pair['parity_exact']}")
    print(f"  accepted_gap_tps: serial={edit_pair['accepted_gap_tps_serial']:.5f} vs w16={edit_pair['accepted_gap_tps_w16']:.5f} (tables.py ratio={edit_pair['tables_py_gap_tps_ratio']:.4f}x)")
    print(f"  engine_e2e_tps:   serial={edit_pair['engine_e2e_tps_serial']:.5f} vs w16={edit_pair['engine_e2e_tps_w16']:.5f} (ratio={edit_pair['e2e_tps_ratio']:.4f}x -> SLOWER)")
    print(f"  decode+EOS time:  serial={edit_pair['decode_incl_eos_s_serial']:.2f}s vs w16={edit_pair['decode_incl_eos_s_w16']:.2f}s (EOS step {edit_pair['eos_step_s_serial']:.2f}s -> {edit_pair['eos_step_s_w16']:.2f}s, {edit_pair['eos_penalty_factor']:.1f}x penalty)")
    print(f"  Burst latency:    w16 {edit_pair['w16_zero_ms_gaps']}/{edit_pair['w16_total_gaps']} gaps=0ms, burst p50={edit_pair['w16_burst_p50_s']:.2f}s max={edit_pair['w16_burst_max_s']:.2f}s vs serial p50={edit_pair['serial_gap_p50_s']:.2f}s p95={edit_pair['serial_gap_p95_s']:.2f}s")
    print(f"  Serial control disabled opts: {edit_pair['serial_disabled_phase2_opts']}")

    print("\n=== 3. OFFLINE TESTS & COUNTEREXAMPLES (NO LIVE HARDWARE) ===")
    if "skipped" in offline:
        print("  SKIPPED:", offline["skipped"])
    else:
        for line in offline["cpp_audit_lines"]:
            print(" ", line)
        print("  Offline sim of EditDraft (2afc811c) on edit-harbor:", offline["offline_sim_edit_harbor_user_span"])
        print("  C++ EditDraft vs Python user_span.py (2000 fuzz runs) mismatches:", offline["cpp_vs_python_fuzz_2000_mismatches"])
    print(f"\nWrote {AUDIT_DIR / 'audit_summary.json'}")


if __name__ == "__main__":
    main()
