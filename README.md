# rdma-research-utils

RDMA accounting/verification tools, hardware diagnostic probes and node
safety monitors from Nivluma Research's two-node Thunderbolt-RDMA
(37.38 Gbps measured) DeepSeek-V4.1 inference program.

## Components

| Path | Component | Platform |
| --- | --- | --- |
| `audit/repro_audit.py` | Reproduces audit-log counters from raw traces; verifies announced totals exactly. | Linux/macOS |
| `audit/reconstruct_audit.py` | Reconstructs an audit trail for a run set. | Linux/macOS |
| `audit/cost_analysis.py` | Exact RDMA frame/byte model vs measured counters. | Linux/macOS |
| `tracecore/` | Vendored trace parsers shared by the audit tools. | — |
| `probes/basis_probe.cpp` | Standalone expert-basis/concurrency microbenchmark (`test_basis.py` builds & validates it). | Linux/macOS |
| `probes/probe.cpp` | Packed-projection probe: reads native safetensors experts, compares packed CPU/Metal projections against FP64 oracles. `--mock` fixture mode runs on Linux. | macOS (full), Linux (mock) |
| `probes/engram_probe.cpp`, `io_probe.cpp` | Engram/IO read-path diagnostics on the real checkpoint. | macOS |
| `probes/second_drive.cpp` | Physical concurrency diagnostic targeting an independent volume (`NIVLUMA_PROBE_VOL`). Needs `expert_bank.hpp` from a warpgrid deepseek1214 checkout. | macOS |
| `probes/probe_plan.py`, `analyze_probe.py`, `route_reuse.py`, `breakeven.py` | Probe planning/analysis and RDMA break-even model. | Linux/macOS |
| `probes/sol/` | Vendored "Sol" Track-B prototype sources (`track_b*`) required to build the probe. | — |
| `probes/pinned/` | Pinned header extraction from warpgrid commit `98277090652b931bf9580f9f5c0b49dad8db7889` (`json.hpp` upstream Apache-2.0; `layout.inc`, `cpu_reference.hpp` Nivluma). | — |
| `probes/run_probe.sh` | Coordinator-side probe runner. | macOS |
| `monitors/node_guard.py` | Node safety guard: deadline enforcement, swap/RSS pressure, thermal cutoffs, process-group containment. Required run dir overridable via `NIVLUMA_GUARD_DIR`. | Linux/macOS |
| `monitors/device.m`, `thermal.m` | Metal device capability + thermal state probes. | macOS |

## Requirements

- Python ≥ 3.10 (stdlib only) for the audit/analysis tools.
- C++17 for `basis_probe.cpp`; C++20 for `probe.cpp`.
- `RDMA_UTILS_DATA` — fixture root (default `./data`).

## Running the tests

```bash
python3 monitors/test_node_guards.py     # safety-logic mocks, no real signals
python3 probes/test_basis.py             # compiles basis_probe.cpp, runs cases

# projection probe (Linux mock mode)
cd probes
includes=(-Isol -Ipinned/src -Ipinned/src/models/deepseek1214 \
  -Ipinned/src/models/deepseek1214/metal)
c++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off \
  "${includes[@]}" sol/track_b.cpp probe.cpp -o build/probe
python3 test_probe.py build/probe
```

See `probes/README.md` for the macOS Metal build and coordinator-run details.

## Limitations

- The full probe path (real checkpoint + Metal) is macOS-only; on Linux only
  the `--mock` fixture mode and `basis_probe` run.
- `second_drive.cpp`, `engram_probe.cpp`, `io_probe.cpp` are shipped as
  source for the documented platform; `second_drive.cpp` additionally needs
  `expert_bank.hpp` (+ its `admission.hpp`/`numerics.hpp` deps) from a
  warpgrid deepseek1214 checkout (`WARPGRID_REPO`). The pinned commit is
  currently unpublished research work, so that build is optional.
- `audit/repro_audit.py`'s section 3 (tileaudit C++ counterexample
  harnesses) likewise needs pinned engine sources — see
  `audit/tileaudit/README.md`; it reports `skipped` when they are absent
  and the rest of the audit still runs.
- `monitors/node_guard.py` enforces a fixed run-directory as a safety
  property; set `NIVLUMA_GUARD_DIR` to the absolute approved
  run directory before invoking it. Missing, relative or mismatched paths are rejected.
- `python3 audit/reconstruct_audit.py data summary.json` reports each missing target
  on stderr and in `missing_inputs`. It writes the available results and exits 2
  if any expected log is absent; exit 0 means all target files were present.
- Audit tools verify *accounting*, not inference quality.

## License

Apache-2.0. Copyright 2026 Nivluma Research. `pinned/src/json.hpp` is
upstream warpgrid code (Apache-2.0, not authored by Nivluma). See `LICENSE`.
