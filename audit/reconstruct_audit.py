#!/usr/bin/env python3
"""Independent OFFLINE reconstruction of live Warpgrid Phase 2 logs.

Reads coordinator root logs read-only using Python standard library only
(no imports from phase2/offline/{score,rollup,verify_spec,traffic_check}.py).
"""
import os
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("RDMA_UTILS_DATA", Path(__file__).resolve().parents[1] / "data"))
LOGS = ROOT / "phase2/logs"
OUT_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "reconstruct_summary.json"

EXPERT_BYTES = 18800640
ROW_BYTES = 22912
EXPECTED_MODEL = "1589ebaad349c28fa53ee02584ff0b48c1728522"
MAX_GUARD_END = 1797378625


def kv_fields(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([^ ,)]+)", line))


def parse_routes(text: str, prefix: str = "route ", unique: bool = True):
    routes = {} if unique else []
    bad_sum = 0
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        parts = line.split()
        pos, layer = int(parts[1]), int(parts[2])
        entries = {}
        for tok in parts[3:]:
            eid_s, w_s = tok.split("@")
            eid, w = int(eid_s), float(w_s)
            assert 0 <= eid < 384 and 0.0 <= w <= 1.50001
            entries[eid] = w
        assert len(entries) == 6
        if abs(sum(entries.values()) - 1.5) >= 2e-5:
            bad_sum += 1
        key = (pos, layer)
        if unique:
            assert key not in routes, f"duplicate route {key}"
            routes[key] = entries
        else:
            routes.append((key, entries))
    return routes, bad_sum


def parse_log(path: Path) -> dict:
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    hdr = json.loads(lines[0])
    meta = hdr.get("meta", {})
    jobs = hdr.get("jobs", {})
    env1 = {x.split("=", 1)[0]: x.split("=", 1)[1] for x in jobs.get("1", []) if str(x).startswith("DS1214_")}
    env2 = {x.split("=", 1)[0]: x.split("=", 1)[1] for x in jobs.get("2", []) if str(x).startswith("DS1214_")}
    env_diff = {k: (env1.get(k), env2.get(k)) for k in sorted(set(env1) | set(env2)) if env1.get(k) != env2.get(k)}

    guards = re.findall(r"^guard exit=(\d+) (.*)$", text, re.M)
    complete = (len(guards) == 2 and all(int(code) == 0 for code, _ in guards)
                and "failed:" not in text and "Traceback" not in text)

    pr = re.search(r"^load_s=(\S+) prompt=([0-9,]+) greedy n=(\d+)$", text, re.M)
    if not pr:
        return {"tag": path.stem, "complete": False, "sha256": sha256, "reason": "no prompt line"}

    load_s = float(pr.group(1))
    prompt_ids = [int(x) for x in pr.group(2).rstrip(",").split(",")]
    n_limit = int(pr.group(3))

    spec_m = re.search(r"^speculation draft=(\w+) width=(\d+)$", text, re.M)
    is_spec = spec_m is not None

    digests = [(int(i), d) for i, d in re.findall(r"^logits_sha256 (\d+) ([0-9a-f]{64})$", text, re.M)]
    routes, bad_route_sum = parse_routes(text, "route ", unique=True)
    discarded, bad_disc_sum = parse_routes(text, "discarded_route ", unique=False)

    if is_spec:
        outs = re.findall(r"^verified (\d+) id=(\d+) since_load_s=(\S+) top=(\d+)@", text, re.M)
        out_ids = [int(o[1]) for o in outs]
        top_ok = all(int(o[1]) == int(o[3]) and int(o[0]) == idx for idx, o in enumerate(outs))
        step_times = [float(o[2]) for o in outs]
    else:
        outs = re.findall(r"^output (\d+) id=(\d+) seconds=(\S+) .* top=(\d+)@", text, re.M)
        out_ids = [int(o[1]) for o in outs]
        top_ok = all(int(o[1]) == int(o[3]) and int(o[0]) == idx for idx, o in enumerate(outs))
        step_times = [float(o[2]) for o in outs]

    eos = bool(out_ids and out_ids[-1] == 1)
    visible = len(out_ids) - int(eos)
    expected_routes = 40 * (len(prompt_ids) + len(out_ids) - 1)
    routes_complete = (len(routes) == expected_routes and bad_route_sum == 0 and
                       set(routes.keys()) == {(p, l) for p in range(len(prompt_ids) + len(out_ids) - 1) for l in range(40)})

    # Parse nodes
    parts = text.split("=== node ")
    nodes = []
    for idx in (1, 2):
        if len(parts) <= idx:
            continue
        sec = parts[idx]
        g = kv_fields(re.findall(r"^(guard exit=.*)$", sec, re.M)[0]) if re.findall(r"^(guard exit=.*)$", sec, re.M) else {}
        acc = kv_fields(re.findall(r"^(accounting .*)$", sec, re.M)[0]) if re.findall(r"^(accounting .*)$", sec, re.M) else {}
        met = kv_fields(re.findall(r"^(\[ds1214_metal_stats\] .*)$", sec, re.M)[0]) if re.findall(r"^(\[ds1214_metal_stats\] .*)$", sec, re.M) else {}
        rdma = kv_fields(re.findall(r"^(peer activation_bytes=.*)$", sec, re.M)[0]) if re.findall(r"^(peer activation_bytes=.*)$", sec, re.M) else {}
        bank = kv_fields(re.findall(r"^(bank installed_bytes=.*)$", sec, re.M)[0]) if re.findall(r"^(bank installed_bytes=.*)$", sec, re.M) else {}
        nodes.append({"guard": g, "accounting": acc, "metal": met, "rdma": rdma, "bank": bank})

    # Reconstruct timing & rates
    rec = {
        "tag": path.stem,
        "complete": complete,
        "sha256": sha256,
        "case": meta.get("case"),
        "source": meta.get("source"),
        "model_ok": meta.get("model") == EXPECTED_MODEL,
        "guard_end": hdr.get("guard_end"),
        "guard_end_ok": hdr.get("guard_end", 0) <= MAX_GUARD_END,
        "binary_digests_match": meta.get("digests", {}).get("1") == meta.get("digests", {}).get("2"),
        "env_diff_rank1_vs_rank2": env_diff,
        "is_spec": is_spec,
        "prompt_len": len(prompt_ids),
        "n_limit": n_limit,
        "outputs": len(out_ids),
        "visible": visible,
        "eos": eos,
        "top_ok": top_ok,
        "digests_count": len(digests),
        "digests_ordered": [i for i, _ in digests] == list(range(len(out_ids))),
        "routes_count": len(routes),
        "routes_complete": routes_complete,
        "load_s": load_s,
        "output_ids": out_ids,
        "digests": [d for _, d in digests],
        "routes_obj": routes,  # stripped before JSON dump
        "env1": env1,
        "nodes": nodes,
    }

    if is_spec:
        draft_mode, width = spec_m.group(1), int(spec_m.group(2))
        calls = [dict(re.findall(r"(\w+)=(\S+)", l)) for l in lines if l.startswith("verification call=")]
        tot = kv_fields(re.findall(r"^(verified_total .*)$", text, re.M)[0])
        batches = [(int(c), float(t)) for c, t in re.findall(r"^release_batch count=(\d+) since_load_s=(\S+)$", text, re.M)]
        # Independent greedy replay
        k = 1
        prop_tot = acc_tot = 0
        pos_hist = [{"attempts": 0, "reached": 0, "accepted": 0} for _ in range(width)]
        replay_ok = True
        for j, c in enumerate(calls):
            inp = [int(x) for x in c["inputs"].rstrip(",").split(",")]
            tgt = [int(x) for x in c["target"].rstrip(",").split(",")]
            if int(c["call"]) != j or int(c["pos"]) != len(prompt_ids) + k - 1 or inp[0] != out_ids[k - 1]:
                replay_ok = False
            used = 1
            for i in range(len(inp) - 1):
                pos_hist[i]["attempts"] += 1
            for i, g in enumerate(inp[1:]):
                pos_hist[i]["reached"] += 1
                if tgt[i] == 1 or g != tgt[i]:
                    break
                pos_hist[i]["accepted"] += 1
                used += 1
            if (out_ids[k:k + used] != tgt[:used] or used != int(c["used"]) or
                    int(c["proposed"]) != len(inp) - 1 or int(c["accepted"]) != used - 1 or
                    int(c["rejected"]) != len(inp) - used):
                replay_ok = False
            prop_tot += len(inp) - 1
            acc_tot += used - 1
            k += used
        if k != len(out_ids):
            replay_ok = False

        ttft = step_times[0]
        gaps_s = step_times[visible - 1] - step_times[0]
        total_s = float(tot["total_s"])
        gap_tps = (visible - 1) / float(tot["gaps_s"])
        e2e_tps = visible / (load_s + total_s)
        rel_times = [t for cnt, t in batches for _ in range(cnt)][:visible]
        rel_gaps = [y - x for x, y in zip(rel_times, rel_times[1:])]
        zero_gaps = sum(1 for g in rel_gaps if g == 0.0)
        rec.update({
            "draft_mode": draft_mode,
            "width": width,
            "calls": len(calls),
            "proposed": prop_tot,
            "accepted_draft": acc_tot,
            "rejected": prop_tot - acc_tot,
            "accept_rate": (acc_tot / prop_tot) if prop_tot else None,
            "discarded_routes": len(discarded),
            "discarded_routes_expected": (prop_tot - acc_tot) * 40,
            "discarded_routes_ok": len(discarded) == (prop_tot - acc_tot) * 40 and bad_disc_sum == 0,
            "spec_replay_ok": replay_ok,
            "draft_s": sum(float(c["draft_s"]) for c in calls),
            "verify_s": sum(float(c["verify_s"]) for c in calls),
            "ttft_after_load_s": ttft,
            "gaps_s_from_steps": gaps_s,
            "gaps_s_logged": float(tot["gaps_s"]),
            "accepted_gap_tps": gap_tps,
            "flush_gap_tps": len(rel_gaps) / sum(rel_gaps) if rel_gaps else None,
            "flush_gap_ms_p50": 1000.0 * statistics.median(rel_gaps) if rel_gaps else None,
            "flush_zero_gaps": zero_gaps,
            "flush_total_gaps": len(rel_gaps),
            "engine_end_to_end_tps": e2e_tps,
            "pos_hist": pos_hist,
            "verify_call_sums": {
                f: sum(int(c[f]) for c in calls if f in c)
                for f in ("draft_source", "target_source", "draft_base", "target_base",
                          "peer_logical", "activation_bytes", "scratch_read", "scratch_write")
            },
        })
    else:
        ttft = step_times[0]
        gaps = step_times[1:visible]
        gap_tps = len(gaps) / sum(gaps) if gaps else None
        e2e_tps = visible / (load_s + sum(step_times))
        rec.update({
            "ttft_after_load_s": ttft,
            "gaps": len(gaps),
            "gap_s": sum(gaps),
            "accepted_gap_tps": gap_tps,
            "gap_ms_p50": 1000.0 * statistics.median(gaps) if gaps else None,
            "gap_ms_p95": 1000.0 * sorted(gaps)[math.ceil(0.95 * len(gaps)) - 1] if gaps else None,
            "engine_end_to_end_tps": e2e_tps,
        })

    # Optional telemetry lines (ordered attention, head_baseline, split_head, sense, track_b)
    attn_lines = [kv_fields(l) for l in lines if l.startswith("attention_path=")]
    if attn_lines:
        last_a = attn_lines[-1]
        rec["attention_telemetry"] = {
            "path": last_a["attention_path"],
            "calls": int(last_a["calls"]),
            "slots": int(last_a["slots"]),
            "seconds": float(last_a["seconds"]),
        }
    hb_lines = [kv_fields(l) for l in lines if l.startswith("head_baseline ")]
    if hb_lines:
        rec["head_baseline"] = {
            "steps": len(hb_lines),
            "total_gemv_s": sum(float(x["gemv_s"]) for x in hb_lines),
            "total_io_s": sum(float(x["io_s"]) for x in hb_lines),
            "total_wall_s": sum(float(x["wall_s"]) for x in hb_lines),
            "mean_wall_ms": 1000.0 * statistics.mean(float(x["wall_s"]) for x in hb_lines),
        }
    sh_setup = [kv_fields(l) for l in lines if l.startswith("split_head_setup ")]
    sh_steps = [kv_fields(l) for l in lines if l.startswith("split_head step=")]
    if sh_setup or sh_steps:
        rec["split_head"] = {
            "setup": sh_setup[0] if sh_setup else None,
            "steps": len(sh_steps),
            "total_local_gemv_s": sum(float(x["local_gemv_s"]) for x in sh_steps),
            "total_remote_s": sum(float(x["remote_s"]) for x in sh_steps),
            "total_join_s": sum(float(x["join_s"]) for x in sh_steps),
            "total_wall_s": sum(float(x["wall_s"]) for x in sh_steps),
            "mean_wall_ms": 1000.0 * statistics.mean(float(x["wall_s"]) for x in sh_steps) if sh_steps else None,
        }
    tb_served = [kv_fields(l) for l in lines if l.startswith("track_b_peer served ")]
    tb_summary = [kv_fields(l) for l in lines if l.startswith("track_b_peer summary ")]
    if tb_served or tb_summary:
        rec["track_b"] = {
            "served_count": len(tb_served),
            "served_rows": sum(int(x["rows"]) for x in tb_served),
            "served_ids": sorted({int(x["id"]) for x in tb_served}),
            "served_file_bytes": sum(int(x["packed_file_bytes"]) for x in tb_served),
            "served_upload_bytes": sum(int(x["metal_weight_upload_bytes"]) for x in tb_served),
            "served_read_verify_s": sum(float(x["read_verify_s"]) for x in tb_served),
            "served_compute_s": sum(float(x["compute_s"]) for x in tb_served),
            "summary": tb_summary[0] if tb_summary else None,
        }

    # Check saved .json if present
    jp = path.with_suffix(".json")
    if jp.exists():
        saved = json.loads(jp.read_text())
        rec["json_sha_match"] = (saved.get("sha256") == sha256)
        saved_gap = saved.get("accepted_gap_tps")
        saved_e2e = saved.get("engine_end_to_end_tps")
        rec["json_gap_tps_diff"] = (abs(saved_gap - rec["accepted_gap_tps"])
                                    if saved_gap is not None and rec["accepted_gap_tps"] is not None else None)
        rec["json_e2e_tps_diff"] = abs(saved_e2e - rec["engine_end_to_end_tps"])
        rec["json_parity_ref"] = saved.get("parity_reference", saved.get("reference"))
    return rec


def compare_parity(ref: dict, cand: dict) -> dict:
    assert ref["prompt_len"] == cand["prompt_len"]
    min_outs = min(len(ref["output_ids"]), len(cand["output_ids"]))
    first_id_diff = next((i for i in range(min_outs) if ref["output_ids"][i] != cand["output_ids"][i]), None)
    if first_id_diff is None and len(ref["output_ids"]) != len(cand["output_ids"]):
        first_id_diff = min_outs
    matched_digests = sum(1 for a, b in zip(ref["digests"], cand["digests"]) if a == b)
    first_digest_diff = next((i for i, (a, b) in enumerate(zip(ref["digests"], cand["digests"])) if a != b), None)

    ra, rb = ref["routes_obj"], cand["routes_obj"]
    common_keys = sorted(set(ra.keys()) & set(rb.keys()))
    diff_sets = []
    diff_weights = []
    l1_sum = 0.0
    common_eids = 0
    per_layer_diff = Counter()
    per_pos_diff = Counter()
    for k in common_keys:
        a, b = ra[k], rb[k]
        common_eids += len(a.keys() & b.keys())
        l1 = sum(abs(a.get(i, 0.0) - b.get(i, 0.0)) for i in (a.keys() | b.keys()))
        l1_sum += l1
        if a.keys() != b.keys():
            diff_sets.append(k)
            per_layer_diff[k[1]] += 1
            per_pos_diff[k[0]] += 1
        elif a != b:
            diff_weights.append(k)
    exact = (ref["output_ids"] == cand["output_ids"] and
             ref["digests"] == cand["digests"] and
             ra == rb)
    return {
        "ref": ref["tag"],
        "cand": cand["tag"],
        "exact_parity": exact,
        "outputs_ref": len(ref["output_ids"]),
        "outputs_cand": len(cand["output_ids"]),
        "first_id_diff": first_id_diff,
        "matched_digests": matched_digests,
        "total_digests_ref": len(ref["digests"]),
        "first_digest_diff": first_digest_diff,
        "common_route_sets": len(common_keys),
        "diff_route_sets": len(diff_sets),
        "same_set_diff_weight": len(diff_weights),
        "first_weight_diff": diff_weights[0] if diff_weights else None,
        "first_route_set_diff": diff_sets[0] if diff_sets else None,
        "route_set_agreement": (len(common_keys) - len(diff_sets)) / len(common_keys) if common_keys else None,
        "common_expert_selections": common_eids,
        "total_expert_selections": 6 * len(common_keys),
        "mean_router_l1": l1_sum / len(common_keys) if common_keys else None,
        "diff_by_layer_min": min(per_layer_diff) if per_layer_diff else None,
        "diff_by_layer_max": max(per_layer_diff) if per_layer_diff else None,
        "diff_prefill_sets": sum(v for pos, v in per_pos_diff.items() if pos < ref["prompt_len"]),
        "diff_decode_sets": sum(v for pos, v in per_pos_diff.items() if pos >= ref["prompt_len"]),
    }


def main():
    targets = [
        "control", "group-old-seed", "group56-seed", "host-seed", "table-seed",
        "peer-seed", "sense-fit", "heads-seed", "stripe-seed", "async-seed",
        "group56-lunar", "table-lunar", "peer-lunar", "sense-eval", "stripe-lunar",
        "v-lunar-serial", "v-lunar-zero", "v-lunar-spark",
        "fused-copy", "v-copy-serial", "v-copy-zero", "v-copy-spark",
        "b1-math-native", "b1-math-mixed",
    ]
    parsed = {}
    missing_inputs = []
    for tag in targets:
        p = LOGS / f"{tag}.log"
        if p.is_file():
            parsed[tag] = parse_log(p)
        else:
            missing_inputs.append(p.name)
            print(f"MISSING INPUT: {p.name}", file=sys.stderr)

    # Canonical controls by case
    controls = {
        "extended": "control",
        "prose": "group56-lunar",
        "copy": "fused-copy",
        "arith_mul_sub_canary": "b1-math-native",
    }

    parity_results = {}
    for tag, rec in parsed.items():
        if not rec.get("complete"):
            continue
        case = rec.get("case")
        ref_tag = controls.get(case)
        if ref_tag and ref_tag in parsed and tag != ref_tag:
            parity_results[tag] = compare_parity(parsed[ref_tag], rec)

    # Extra deep check on b1-math-mixed packed expert hits vs first route divergence
    b1_detail = {}
    if "b1-math-native" in parsed and "b1-math-mixed" in parsed:
        nat, mix = parsed["b1-math-native"], parsed["b1-math-mixed"]
        tb_ids = set(mix["track_b"]["served_ids"])
        # Find earliest layer where a Track B expert is invoked in native/mixed
        tb_hits_by_layer = defaultdict(list)
        for (pos, layer), eids in sorted(nat["routes_obj"].items()):
            for eid in eids:
                gid = layer * 384 + eid
                if gid in tb_ids:
                    tb_hits_by_layer[layer].append((pos, gid))
        first_tb_layer = min(tb_hits_by_layer) if tb_hits_by_layer else None
        b1_detail = {
            "packed_ids_used": sorted(tb_ids),
            "packed_layers_used": sorted(tb_hits_by_layer.keys()),
            "first_packed_layer_invoked": first_tb_layer,
            "first_route_divergence": parity_results["b1-math-mixed"]["first_route_set_diff"],
            "node2_bank_requests": int(mix["nodes"][1]["bank"]["requests"]),
            "node2_metal_fused_experts": int(mix["nodes"][1]["metal"]["fused_experts"]),
            "node2_unaccounted_by_main_metal": (int(mix["nodes"][1]["bank"]["requests"]) -
                                                int(mix["nodes"][1]["metal"]["fused_experts"])),
            "track_b_calls": mix["track_b"]["served_count"],
            "track_b_rows": mix["track_b"]["served_rows"],
            "track_b_read_verify_s": mix["track_b"]["served_read_verify_s"],
            "track_b_compute_s": mix["track_b"]["served_compute_s"],
            "compare_json": json.loads((LOGS / "compare-b1-math.json").read_text()),
        }

    # Print concise table
    print("=== INDEPENDENT LOG RECONSTRUCTION ===")
    for tag, rec in parsed.items():
        if not rec.get("complete"):
            print(f"  {tag:18s} INCOMPLETE ({rec.get('reason', 'running/no guards')})")
            continue
        p = parity_results.get(tag)
        pstr = ("CONTROL" if tag == controls.get(rec.get("case")) else "NO COMPARISON") if p is None else ("EXACT" if p["exact_parity"] else f"DIVERGED(dig={p['matched_digests']}/{p['total_digests_ref']},routes={p['diff_route_sets']}/{p['common_route_sets']})")
        gtps = f"{rec['accepted_gap_tps']:.6f}" if rec["accepted_gap_tps"] is not None else "n/a     "
        e2e = f"{rec['engine_end_to_end_tps']:.6f}"
        extra = ""
        if rec["is_spec"]:
            assert rec["spec_replay_ok"] and rec["discarded_routes_ok"], f"spec replay failed for {tag}"
            extra = f" calls={rec['calls']} acc={rec['accepted_draft']}/{rec['proposed']} disc={rec['discarded_routes']} flush_p50={rec['flush_gap_ms_p50']:.1f}ms(z={rec['flush_zero_gaps']})"
        elif "attention_telemetry" in rec:
            extra = f" attn={rec['attention_telemetry']['path']}({rec['attention_telemetry']['seconds']:.2f}s)"
        if "split_head" in rec:
            sh = rec["split_head"]
            extra += f" split_head_wall={sh['total_wall_s']:.2f}s setup_mbytes={rec['nodes'][0]['rdma'].get('matrix_setup_bytes')}"
        print(f"  {tag:18s} src={rec['source'][:7]} vis={rec['visible']:2d} eos={int(rec['eos'])} gap_tps={gtps} e2e={e2e} sha_ok={rec.get('json_sha_match')} {pstr}{extra}")

    print("\n=== B1-MATH PACKED ROUTE DIVERGENCE ===")
    print(json.dumps(b1_detail, indent=2))

    # Strip large routes_obj before saving summary JSON
    summary = {
        "expected_runs": len(targets),
        "missing_inputs": missing_inputs,
        "runs": {k: {kk: vv for kk, vv in v.items() if kk != "routes_obj"} for k, v in parsed.items()},
        "parity": parity_results,
        "b1_math_detail": b1_detail,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {OUT_JSON} ({len(parsed)}/{len(targets)} inputs present)")
    if missing_inputs:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
