#!/usr/bin/env python3
"""Offline measured cost decomposition & deterministic byte/dispatch/frame projection
for opt-in bounded tiled peer wq_b / wo_b weight reuse (DS1214_TILED_PEER).

Reads existing hardware logs read-only (no SSH, no model access, no hardware calls).
Strictly separates:
  1. Measured two-node M6 hardware observations from phase2/logs/q-*.log.
  2. Exact integer byte, Metal dispatch, memcpy, and 40,960-byte RDMA frame counts.
  3. Modeled Track A wall-clock projections derived from measured component rates.
"""
from __future__ import annotations
import os

import glob
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

WQ_B_WEIGHT_B = 32768 * 1280          # 41,943,040 B (40.00 MiB)
WQ_B_SCALE_B = WQ_B_WEIGHT_B // 1024  # 40,960 B (40.00 KiB)
WO_B_WEIGHT_B = 5120 * 8192           # 41,943,040 B (40.00 MiB)
WO_B_SCALE_B = WO_B_WEIGHT_B // 1024  # 40,960 B (40.00 KiB)
PEER_MAT_TOTAL_B = WQ_B_WEIGHT_B + WQ_B_SCALE_B  # 41,984,000 B
LAYERS = 40
EXPERTS_PER_LAYER = 384
TOTAL_MODEL_EXPERTS = LAYERS * EXPERTS_PER_LAYER  # 15,360
RDMA_STRIDE_B = 40960

# Local Rank-1 Phase-1 tiled matrices per layer (when DS1214_TILED_PEER=dense):
# wq_a [1280,5120] FP8 + wkv [512,5120] FP8 + wo_a [8192,4096] FP8 (8 groups) + ffn.gate [384,5120] BF16
LOCAL_PHASE1_MAT_B_PER_LAYER = (
    (1280 * 5120 + (1280 * 5120) // 1024)
    + (512 * 5120 + (512 * 5120) // 1024)
    + (8192 * 4096 + (8192 * 4096) // 1024)
    + (384 * 5120 * 2)
)  # 46,698,240 B (~44.53 MiB/layer -> 1.781 GB across 40 layers)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def rdma_frames_for_tile(m: int) -> int:
    wq_in = ceil_div(m * 1280 * 4, RDMA_STRIDE_B)
    wq_out = ceil_div(m * 32768 * 4, RDMA_STRIDE_B)
    wo_in = ceil_div(m * 8192 * 4, RDMA_STRIDE_B)
    wo_out = ceil_div(m * 5120 * 4, RDMA_STRIDE_B)
    return wq_in + wq_out + wo_in + wo_out


def parse_measured_log(path: Path) -> Dict[str, Any]:
    raw = path.read_text(errors="replace")
    parts = raw.split("=== node 1 ===\n")[1].split("=== node 2 ===\n")
    n1, n2 = parts[0], parts[1]

    m_pr = re.search(r"prompt=([0-9,]+) greedy n=(\d+)", n1)
    assert m_pr is not None
    n_prompt = m_pr.group(1).count(",")
    outs = re.findall(r"^output (\d+) id=(\d+) seconds=([0-9.]+)", n1, re.M)
    n_outs = len(outs)
    n_decode_steps = n_outs - 1
    n_forward_rows = n_prompt + n_decode_steps
    ttft_s = float(outs[0][2])
    decode_total_s = sum(float(x[2]) for x in outs[1:])

    m_pl = re.search(
        r"^prompt_s_including_head=([0-9.]+) prompt_experts_loaded=(\d+) reused_bytes=(\d+)",
        n1, re.M,
    )
    m_c0 = re.search(
        r"^cache cumulative_ram_hits_bytes=(\d+) resident=(\d+) local_reads=(\d+) "
        r"written=\d+ local_expert_hit_bytes=(\d+) staged_bytes=(\d+) "
        r"cold_wait_s=([0-9.]+) source=(\d+) io_s=([0-9.]+) gemv_s=([0-9.]+)",
        n1, re.M,
    )
    m_att0 = re.search(
        r"^attention_path=(\S+) calls=(\d+) slots=(\d+) seconds=([0-9.]+)", n1, re.M
    )
    m_pe0 = re.search(r"^peer_experts requests=(\d+) rows=(\d+) bytes=(\d+)", n1, re.M)
    m_sc0 = re.search(
        r"^scratch hits=(\d+) misses=(\d+) writes=(\d+) evictions=(\d+) "
        r"written_bytes=(\d+) hit_bytes=(\d+) read_s=([0-9.]+) write_s=([0-9.]+)",
        n1, re.M,
    )

    m_n1_grp = re.search(r"^phase2 grouped=(\d+) rows=(\d+) group_wait_s=([0-9.]+) transfer_s=([0-9.]+)", n1, re.M)
    m_n2_bank = re.search(
        r"^bank installed_bytes=0 requests=(\d+) rows=(\d+) logical_bytes=(\d+) "
        r"bank_read_s=([0-9.]+) bank_compute_s=([0-9.]+)",
        n2, re.M,
    )
    m_rdma = re.search(
        r"^peer activation_bytes=(\d+) matrix_setup_bytes=(\d+) "
        r"frames_each_direction=(\d+) frame_bytes=(\d+)",
        n1, re.M,
    )
    m_n1_m = re.search(
        r"^\[ds1214_metal_stats\] reuse=1 dispatches=(\d+) \(mxfp4=(\d+) fp8=(\d+) bf16=(\d+)\).*?"
        r"pool_peak_mib=([0-9.]+) ceiling_mib=([0-9.]+) gpu_s=([0-9.]+) wall_s=([0-9.]+) "
        r"cmd_buffers=(\d+) host_waits=(\d+)",
        n1, re.M,
    )
    m_n2_m = re.search(
        r"^\[ds1214_metal_stats\] reuse=1 dispatches=(\d+) \(mxfp4=(\d+) fp8=(\d+) bf16=(\d+)\).*?"
        r"pool_peak_mib=([0-9.]+) ceiling_mib=([0-9.]+) gpu_s=([0-9.]+) wall_s=([0-9.]+) "
        r"cmd_buffers=(\d+) host_waits=(\d+)",
        n2, re.M,
    )
    m_acc1 = re.search(r"^accounting node=1 elapsed_s=([0-9.]+) user_s=([0-9.]+) sys_s=([0-9.]+)", n1, re.M)
    m_acc2 = re.search(r"^accounting node=2 elapsed_s=([0-9.]+) user_s=([0-9.]+) sys_s=([0-9.]+)", n2, re.M)
    m_g1 = re.search(r"^guard exit=0 sampled_peak_KiB=(\d+)", n1, re.M)
    m_g2 = re.search(r"^guard exit=0 sampled_peak_KiB=(\d+)", n2, re.M)

    assert all([m_pl, m_c0, m_att0, m_pe0, m_sc0, m_n1_grp, m_n2_bank, m_rdma, m_n1_m, m_n2_m, m_acc1, m_acc2, m_g1, m_g2])

    io_s = float(m_c0.group(8))
    cold_s = float(m_c0.group(6))
    gemv_s = float(m_c0.group(9))
    att_s = float(m_att0.group(4))
    unaccounted_s = ttft_s - io_s - gemv_s - att_s

    n2_fp8_dispatches = int(m_n2_m.group(3))
    assert n2_fp8_dispatches == 80 * n_forward_rows
    n2_metal_wall_s = float(m_n2_m.group(8))
    n2_metal_gpu_s = float(m_n2_m.group(7))
    n2_bank_compute_s = float(m_n2_bank.group(5))

    # Node 2 Metal wall time spent exclusively in wq_b + wo_b run_host_linear:
    n2_fp8_total_wall_s = n2_metal_wall_s - n2_bank_compute_s
    prefill_share = n_prompt / n_forward_rows
    n2_prefill_fp8_metal_wall_s = n2_fp8_total_wall_s * prefill_share
    per_fp8_call_metal_wall_ms = 1000.0 * n2_fp8_total_wall_s / n2_fp8_dispatches

    return {
        "file": path.name,
        "prompt_tokens": n_prompt,
        "generated_outputs": n_outs,
        "forward_rows": n_forward_rows,
        "ttft_s": ttft_s,
        "decode_total_s": round(decode_total_s, 4),
        "io_s": io_s,
        "cold_wait_s": cold_s,
        "scratch_write_s": float(m_sc0.group(8)),
        "gemv_s": gemv_s,
        "attend_s": att_s,
        "unaccounted_peer_and_host_s": round(unaccounted_s, 4),
        "unaccounted_per_token_s": round(unaccounted_s / n_prompt, 6),
        "gemv_per_token_s": round(gemv_s / n_prompt, 6),
        "prompt_experts_loaded": int(m_pl.group(2)),
        "peer_experts_prefill_requests": int(m_pe0.group(1)),
        "peer_experts_prefill_rows": int(m_pe0.group(2)),
        "node1_transfer_wait_s": float(m_n1_grp.group(4)),
        "node2_metal_wall_s": n2_metal_wall_s,
        "node2_metal_gpu_s": n2_metal_gpu_s,
        "node2_bank_read_s": float(m_n2_bank.group(4)),
        "node2_bank_compute_s": n2_bank_compute_s,
        "node2_fp8_dispatches_total": n2_fp8_dispatches,
        "node2_fp8_dispatches_prefill": 80 * n_prompt,
        "node2_fp8_prefill_memcpy_bytes": 80 * n_prompt * PEER_MAT_TOTAL_B,
        "node2_fp8_prefill_metal_wall_s": round(n2_prefill_fp8_metal_wall_s, 4),
        "node2_per_fp8_call_metal_wall_ms": round(per_fp8_call_metal_wall_ms, 4),
        "node1_metal_dispatches": int(m_n1_m.group(1)),
        "node1_fp8_dispatches": int(m_n1_m.group(3)),
        "node1_bf16_dispatches": int(m_n1_m.group(4)),
        "node1_pool_peak_mib": float(m_n1_m.group(5)),
        "node2_pool_peak_mib": float(m_n2_m.group(5)),
        "node1_rss_peak_mib": round(int(m_g1.group(1)) / 1024.0, 2),
        "node2_rss_peak_mib": round(int(m_g2.group(1)) / 1024.0, 2),
        "rdma_activation_bytes": int(m_rdma.group(1)),
        "rdma_matrix_setup_bytes": int(m_rdma.group(2)),
        "rdma_frames_each_direction": int(m_rdma.group(3)),
    }


def exact_prefill_mechanics(n_prompt: int, chunk_rows: int, tile_rows: int, mode: str) -> Dict[str, Any]:
    num_chunks = ceil_div(n_prompt, chunk_rows)
    tiles_total = 0
    frames_per_layer = 0
    for c0 in range(0, n_prompt, chunk_rows):
        clen = min(chunk_rows, n_prompt - c0)
        if mode == "off":
            tiles_total += clen
            frames_per_layer += clen * rdma_frames_for_tile(1)
        else:
            for t0 in range(0, clen, tile_rows):
                tm = min(tile_rows, clen - t0)
                tiles_total += 1
                frames_per_layer += rdma_frames_for_tile(tm)

    peer_calls = 80 * tiles_total
    baseline_peer_calls = 80 * n_prompt
    peer_memcpy_bytes = peer_calls * PEER_MAT_TOTAL_B
    baseline_peer_memcpy_bytes = baseline_peer_calls * PEER_MAT_TOTAL_B
    peer_rdma_frames = LAYERS * frames_per_layer
    baseline_rdma_frames = LAYERS * n_prompt * rdma_frames_for_tile(1)

    # Node 1 Phase-1 local dispatches (wq_a=1, wkv=1, wo_a=8, ffn.gate=1 -> 11 dispatches/layer):
    base_n1_phase1_dispatches = LAYERS * 11 * n_prompt
    tiled_n1_phase1_dispatches = (
        LAYERS * 11 * tiles_total if mode == "dense" else base_n1_phase1_dispatches
    )
    base_n1_phase1_memcpy_b = LAYERS * n_prompt * LOCAL_PHASE1_MAT_B_PER_LAYER
    tiled_n1_phase1_memcpy_b = (
        LAYERS * tiles_total * LOCAL_PHASE1_MAT_B_PER_LAYER
        if mode == "dense"
        else base_n1_phase1_memcpy_b
    )

    return {
        "n_prompt": n_prompt,
        "chunk_rows": chunk_rows,
        "num_chunks": num_chunks,
        "mode": mode,
        "tile_rows": 1 if mode == "off" else tile_rows,
        "peer_wq_wo_calls": peer_calls,
        "saved_peer_calls": baseline_peer_calls - peer_calls,
        "node2_fp8_memcpy_GB": round(peer_memcpy_bytes / 1e9, 3),
        "saved_node2_fp8_memcpy_GB": round((baseline_peer_memcpy_bytes - peer_memcpy_bytes) / 1e9, 3),
        "prefill_wq_wo_rdma_frames": peer_rdma_frames,
        "saved_rdma_frames": baseline_rdma_frames - peer_rdma_frames,
        "node1_phase1_dispatches": tiled_n1_phase1_dispatches,
        "saved_node1_phase1_dispatches": base_n1_phase1_dispatches - tiled_n1_phase1_dispatches,
        "saved_node1_phase1_memcpy_GB": round(
            (base_n1_phase1_memcpy_b - tiled_n1_phase1_memcpy_b) / 1e9, 3
        ),
    }


def project_wall_clock(
    n_prompt: int,
    chunk_rows: int,
    tile_rows: int,
    mode: str,
    ref_325: Dict[str, Any],
    ref_478: Dict[str, Any],
    decode_visible_tokens: int = 15,
) -> Dict[str, Any]:
    """Empirical rate model anchored directly to measured N=325 (557.545s) and N=478 (815.743s)."""
    mech = exact_prefill_mechanics(n_prompt, chunk_rows, tile_rows, mode)

    # 1. Routed expert I/O curve (saturates boundedly at 15,360 total experts per chunk):
    # Calibrate effective routing diversity alpha from N=325 (6801) and N=478 (9462):
    # At N=478, 9462 / 15360 = 61.60% of all model experts; ms_per_expert = 339.619 / 9462 = 35.893 ms.
    ms_per_expert = ref_478["io_s"] / ref_478["prompt_experts_loaded"]
    if n_prompt == 325:
        est_experts = ref_325["prompt_experts_loaded"]
        est_io_s = ref_325["io_s"]
    elif n_prompt == 478:
        est_experts = ref_478["prompt_experts_loaded"]
        est_io_s = ref_478["io_s"]
    else:
        # Calibrated occupancy per chunk: 1 - exp(-k_eff * clen), k_eff fitted to N=478 -> 9462:
        k_eff = -math.log(1.0 - 9462.0 / TOTAL_MODEL_EXPERTS) / 478.0
        est_experts = 0
        for c0 in range(0, n_prompt, chunk_rows):
            clen = min(chunk_rows, n_prompt - c0)
            est_experts += int(round(TOTAL_MODEL_EXPERTS * (1.0 - math.exp(-k_eff * clen))))
        est_io_s = est_experts * ms_per_expert

    # 2. CPU ordered attention ('heads'): quadratic + sliding window fit to (325 -> 6.075s, 478 -> 10.934s)
    # 6.075 / 325^1.522 ~= 10.934 / 478^1.522
    if n_prompt == 325:
        est_att_s = ref_325["attend_s"]
    elif n_prompt == 478:
        est_att_s = ref_478["attend_s"]
    else:
        p_exp = math.log(ref_478["attend_s"] / ref_325["attend_s"]) / math.log(478.0 / 325.0)
        est_att_s = ref_478["attend_s"] * ((n_prompt / 478.0) ** p_exp)

    # 3. Unaccounted / Peer wq_b+wo_b + host glue:
    # Measured slope (331.248 - 228.647) / (478 - 325) = 0.6706 s/tok, intercept = 10.70 s
    # (one-time 3.36 GB matrix_setup TCP upload ~4.2 s + chunk setup).
    # Inside the 0.6706 s/tok slope:
    #   - Measured Node-2 FP8 Metal wall time = 6.3235 ms/call * 80 = 0.5059 s/tok:
    #       * ~0.92 ms/call (0.0736 s/tok) actual GPU FP8 GEMV compute
    #       * ~5.4035 ms/call (0.4323 s/tok) per-call 40 MiB CPU->MTLBuffer memcpy + CB commit/wait
    #   - Measured TCP/RDMA synchronous roundtrip & host glue = 0.1647 s/tok:
    #       * ~0.0082 s/tok irreducible RDMA wire payload (189.44 KB * 40 / ~1.8 GB/s duplex) + CPU norms/RoPE/HC (~0.042 s/tok)
    #       * ~0.1145 s/tok per-call TCP ctrl + lockstep RDMA rendezvous latency across 80 calls/tok
    setup_fixed_s = 10.70
    per_peer_call_overhead_s = (0.4323 + 0.1145) / 80.0  # 6.835 ms per peer call (memcpy + CB wait + TCP/RDMA sync)
    per_tok_peer_gpu_and_wire_s = 0.0736 + 0.0082        # 0.0818 s/tok irreducible GPU GEMV + RDMA payload
    per_tok_cpu_glue_s = 0.0420                          # norms, RoPE, HC expand/collapse, router sort

    peer_and_host_s = (
        setup_fixed_s
        + mech["peer_wq_wo_calls"] * per_peer_call_overhead_s
        + n_prompt * (per_tok_peer_gpu_and_wire_s + per_tok_cpu_glue_s)
    )

    # Overlap credit when DS1214_TILED_PEER=1 ("peer") or "dense":
    # Rank-1 local wkv + kv_norm + RoPE (~0.022 s/tok in peer mode, ~0.006 s/tok in dense mode)
    # executes concurrently while Rank-0 runs tiled wq_b (~0.041 s/tok).
    if mode == "peer":
        overlap_credit_s = 0.020 * n_prompt
    elif mode == "dense":
        overlap_credit_s = 0.006 * n_prompt
    else:
        overlap_credit_s = 0.0

    # 4. Node 1 Metal gemv_s:
    # Measured slope: (133.942 - 93.304) / (478 - 325) = 0.2656 s/tok, intercept = 6.98 s (head + fixed).
    # Inside 0.2656 s/tok:
    #   - Phase-2/3 batched local + shared experts: ~0.046 s/tok (unchanged)
    #   - Enrgam wkv (2 layers) + indexer/compressor: ~0.026 s/tok (unchanged)
    #   - Phase-1 M=1 local wq_a, wkv, wo_a (8 groups!), ffn.gate: ~0.1936 s/tok:
    #       * ~0.0296 s/tok irreducible GPU GEMV compute
    #       * ~0.1640 s/tok per-call weight memcpy (1.781 GB/tok!) + 440 CB commit/wait roundtrips/tok
    gemv_fixed_s = 6.98
    per_local_tile_set_overhead_s = 0.1640  # per tile across 40 layers (440 dispatches)
    if mode == "dense":
        tiles_count = mech["peer_wq_wo_calls"] // 80
        est_gemv_s = (
            gemv_fixed_s
            + n_prompt * (0.0460 + 0.0260 + 0.0296)
            + tiles_count * per_local_tile_set_overhead_s
        )
    else:
        if n_prompt == 325:
            est_gemv_s = ref_325["gemv_s"]
        elif n_prompt == 478:
            est_gemv_s = ref_478["gemv_s"]
        else:
            est_gemv_s = gemv_fixed_s + 0.2656 * n_prompt

    est_ttft_s = est_io_s + est_gemv_s + est_att_s + peer_and_host_s - overlap_credit_s
    load_s = 3.48
    # Measured decode step time after warm prefill (~4.2 s/step * decode_visible_tokens)
    est_decode_s = 4.20 * decode_visible_tokens
    est_total_job_s = load_s + est_ttft_s + est_decode_s

    return {
        **mech,
        "est_unique_experts_loaded": est_experts,
        "est_io_s": round(est_io_s, 2),
        "est_gemv_s": round(est_gemv_s, 2),
        "est_attend_s": round(est_att_s, 2),
        "est_peer_and_host_s": round(peer_and_host_s - overlap_credit_s, 2),
        "est_overlap_saved_s": round(overlap_credit_s, 2),
        "est_ttft_s": round(est_ttft_s, 2),
        "est_total_with_15_decode_s": round(est_total_job_s, 2),
        "under_1800s_guard": est_total_job_s < 1800.0,
        "guard_margin_s": round(1800.0 - est_total_job_s, 2),
    }


def main() -> None:
    root = Path(os.environ.get("RDMA_UTILS_DATA", Path(__file__).resolve().parents[1] / "data"))
    logs_dir = root / "phase2" / "logs"

    c325 = parse_measured_log(logs_dir / "q-context_cross_window_synthesis.log")
    c367 = parse_measured_log(logs_dir / "q-tools_v41_dsml_invoke.log")
    c478 = parse_measured_log(logs_dir / "q-tools_v41_result_followup.log")

    projections: List[Dict[str, Any]] = []
    for n in (325, 478, 512, 1024, 1025, 1536, 2048):
        for mode, tr in [("off", 1), ("serial", 64), ("peer", 64), ("peer", 128), ("dense", 64), ("dense", 128)]:
            projections.append(project_wall_clock(n, 2048, tr, mode, c325, c478))

    report = {
        "provenance": "Measured baseline logs read-only from phase2/logs; projections clearly separated from measured hardware runs.",
        "measured_long_prefill_baselines": [c325, c367, c478],
        "modeled_projections": projections,
    }

    out_json = Path(__file__).resolve().parent / "cost_analysis.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")

    print("=== MEASURED HARDWARE BASELINES (READ-ONLY LOGS) ===")
    for m in (c325, c367, c478):
        print(
            f"  {m['file']:<38} N={m['prompt_tokens']:4d}  TTFT={m['ttft_s']:7.3f}s  "
            f"io={m['io_s']:6.2f}s  gemv={m['gemv_s']:6.2f}s  att={m['attend_s']:5.2f}s  "
            f"peer+host={m['unaccounted_peer_and_host_s']:6.2f}s ({m['unaccounted_per_token_s']:.3f}s/tok)  "
            f"N2_fp8_wall={m['node2_fp8_prefill_metal_wall_s']:6.2f}s  "
            f"N2_fp8_memcpy={m['node2_fp8_prefill_memcpy_bytes']/1e9:7.2f}GB"
        )

    print("\n=== DETERMINISTIC MECHANICS & MODELED WALL-CLOCK PROJECTIONS (chunk_rows=2048, +15 decode steps) ===")
    hdr = (
        f"{'N':>5} {'mode':<7} {'T':>3} {'peer_calls':>10} {'N2_cpy_GB':>9} "
        f"{'saved_frm':>9} {'TTFT_s':>8} {'total_s':>8} {'<1800s_margin':>14}"
    )
    print(hdr)
    print("-" * len(hdr))
    for p in projections:
        if p["mode"] in ("off", "peer", "dense") and (p["mode"] == "off" or p["tile_rows"] in (64, 128)):
            print(
                f"{p['n_prompt']:5d} {p['mode']:<7} {p['tile_rows']:3d} "
                f"{p['peer_wq_wo_calls']:10d} {p['node2_fp8_memcpy_GB']:9.3f} "
                f"{p['saved_rdma_frames']:9d} {p['est_ttft_s']:8.2f} "
                f"{p['est_total_with_15_decode_s']:8.2f} {p['guard_margin_s']:+13.2f}s"
            )


if __name__ == "__main__":
    main()
