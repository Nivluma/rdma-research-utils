# DeepSeek 1214 packed projection probe

Sample one to four explicit routed experts. Read the complete W1, W2 and W3 matrices for each selected expert from the local native safetensors checkpoint. Compare direct Sol packed CPU and Metal projections against each format's FP64 scalar output. Compare format error separately against the pinned CPU oracle on the original native bytes.

Every run includes a reproducible synthetic, unweighted projection. The W1 and W3 input is shared. W2 uses its own synthetic vector at the intermediate width. An optional locally supplied activation file adds a second row to all comparisons. Every output row of each selected matrix is checked. The probe keeps one source matrix and one packed representation in RAM at a time.

## Files

| File | Purpose |
| --- | --- |
| `checkpoint.hpp` | Read-only 1214 safetensors reader, bounded tensor plans, deadline checks and read accounting |
| `probe.cpp` | CLI, input quantization, CPU oracles, parity checks and JSONL reporting |
| `projection.metal` | Isolated matrix projection using Sol's existing weight and MXFP8 loaders and SIMD arithmetic |
| `projection_metal.hpp`, `projection_metal.mm` | One reusable Metal pipeline with shared-buffer uploads and synchronous dispatch timing |
| `test_probe.py` | Generates two small local synthetic shards and exercises CPU-only paths and guards |
| `pinned/`, `build/` | Git-ignored source extraction, binaries and local test or result files |

## Pinned source extraction

Run from `probes/`. The Git archive contains three source files and may be prepared on the source host for the Mac build. The Sol prototype sources are vendored under `sol/` (Nivluma original). On Linux, SOL_DIR defaults to the vendored `sol/` directory in this repository. `WARPGRID_REPO` must point to a warpgrid checkout containing commit `98277090652b931bf9580f9f5c0b49dad8db7889` (currently unpublished research work); a prepared `pinned/` extraction is already vendored here, so the checkout is only needed to re-extract or to build `second_drive.cpp`.

```bash
set -o pipefail
mkdir -p pinned build
git -C "$WARPGRID_REPO" archive \
  98277090652b931bf9580f9f5c0b49dad8db7889 \
  src/json.hpp src/models/deepseek1214/layout.inc \
  src/models/deepseek1214/metal/cpu_reference.hpp | tar -xf - -C pinned
```

The reader uses the pinned layout and JSON parser with a narrow `pread` path. It verifies the SHA-256 of the native index and each opened shard header, the pinned shard length, and the selected tensors' names, dtypes, shapes and byte ranges. W1/W3 are 2304 × 5120 and W2 is 5120 × 2304. It reads the index and only the headers of shards that supply the selected tensors. Shard names come from the pinned allowlist. The native reader accepts snapshot symlinks to regular files and validates their targets using the same size and metadata checks. The coordinator's full checkpoint integrity audit covers payload identity.

## Linux CPU-only test

Requires a C++20 compiler and Python 3.9 or later. From `phase2/probe` after extracting the source:

```bash
SOL_DIR=${SOL_DIR:-./sol}
includes=(-I"$SOL_DIR" -Ipinned/src -Ipinned/src/models/deepseek1214 \
  -Ipinned/src/models/deepseek1214/metal)

c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off \
  "${includes[@]}" "$SOL_DIR/track_b.cpp" probe.cpp -o build/probe
python3 -B test_probe.py build/probe

c++ -std=c++20 -O1 -g -Wall -Wextra -Wpedantic -Werror -ffp-contract=off \
  -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie \
  "${includes[@]}" "$SOL_DIR/track_b.cpp" probe.cpp -o build/probe_san
python3 -B test_probe.py build/probe_san
```

Both test runs cover two synthetic experts spanning two shards, all eight arms, all projection outputs and exact read and format sizes. Guard cases cover malformed metadata, path traversal, a shard symlink, invalid vectors and scales, duplicate and excessive samples, and missing or expired coordinator deadlines. The test asserts that fixture files retain their original contents. The CPU-only build accepts just `--mock`. Mock input requires the fixture marker, fixed small shapes and shards capped at 256 KiB.

## Mac build and coordinator run

Requires Apple Clang, Foundation, Metal, and the system CommonCrypto and process accounting interfaces. Build from `probes/` with the same `pinned/` extraction and the vendored Sol sources at `sol/`.

```bash
mkdir -p build
xcrun clang++ -std=c++20 -O3 -Wall -Wextra -ffp-contract=off -fobjc-arc \
  -Isol -c projection_metal.mm -o build/projection_metal.o
xcrun clang++ -std=c++20 -O3 -Wall -Wextra -ffp-contract=off -DPROBE_WITH_METAL \
  -Isol -Ipinned/src -Ipinned/src/models/deepseek1214 \
  -Ipinned/src/models/deepseek1214/metal \
  sol/track_b.cpp probe.cpp build/projection_metal.o \
  -framework Foundation -framework Metal -o build/probe
```

The coordinator holds the exclusive cluster lease, supplies the authorized deadline as `PROBE_DEADLINE` in Unix seconds, and supervises timeout and memory pressure externally. The CLI requires that deadline in live mode and checks it before checkpoint work, between inputs and between bounded CPU and Metal operations. The coordinator's external timeout covers blocking calls already in progress. Example run from `probes/` within the lease:

```bash
./build/probe --checkpoint /models/deepseek-v41-flash-1214 \
  --coordinator-deadline "${PROBE_DEADLINE:?set the authorized Unix deadline}" \
  --sample 4:0 --sample 35:383 --metal-repeats 3 \
  > build/native-1214-probe.jsonl
```

The default compares all eight arms. Repeat `--format` to select a subset such as `--format native --format cb3-corrected --format mixed`. `cb2` and `cb3` use uncorrected codebooks, and the corresponding `-corrected` arms enable one exact correction per 32 weights. `mixed` uses corrected CB3 for W1 and W3 and native MXFP4 for W2. A native raw FP64 baseline is computed for each projection even when `--format native` is omitted. `--metal-repeats` accepts one to five timed submissions after one warm-up for each packed matrix. `--sol-shader FILE` selects the Sol shader path when it differs from `sol/track_b.metal`. The driver compiles a single library at startup by inserting Sol's ABI header and appending the probe kernel to that source in memory.

Add `--activations FILE` to compare a second pair of inputs. The file is a JSON object with flat numeric arrays named `gate_up` (5120 elements) and `down` (2304 elements). Use `gate_up` for a vector at the expert input and `down` for a vector at the W2 input. The same pair is used for every sampled expert. Choose the relevant expert and capture in the coordinator's workflow if the vectors are expert-specific. The probe labels these vectors `externally_supplied` and relies on the coordinator for their provenance. Both synthetic and supplied vectors pass through Sol's BF16 boundary and per-32 MXFP8 quantization. The JSONL contains aggregate errors and excludes input values and weight data.

## JSONL and interpretation

- `setup` identifies the weight source, native revision, open shard count, successful `F_NOCACHE` settings, metadata traffic and phase timing. It also includes the device name and pipeline setup time for Metal.
- `source_read` identifies one layer, expert and role, with exact successful bytes and request count for the weight and scale reads, actual `pread` call count, and separate read and native-reference times. A full native matrix reads 6,266,880 payload bytes, and a full expert reads 18,800,640. The native oracle timing includes the pinned reference's FP32 scratch calculation.
- `format` identifies an arm for one matrix. It reports code, codebook metadata, scale, header, payload and serialized file byte counts. `native_source_shared` identifies the source bytes already accounted for in `source_read`. Sum the source events once for physical read accounting. The format arms use their in-memory packed representations and issue zero checkpoint and packed-file reads. `metal_weight_upload` measures the in-memory copy of the packed payload to a Metal buffer. Timings distinguish pack and validation, scalar CPU, packed CPU, Metal preparation, resident command-buffer wall time and available GPU timestamps. Format timings include both input rows if a second vector was supplied.
- `format.activations` gives per-input maximum absolute error, RMSE, reference L2 norm and relative L2 for the candidate versus raw native, packed CPU versus the candidate scalar oracle, and Metal versus both CPU paths. A zero reference norm produces `null` for relative L2. Arithmetic parity requires RMSE ≤ 1e-7 or relative L2 ≤ 2e-5, and maximum absolute error ≤ 1e-7 + 5e-5 × the largest absolute reference output. The native format also checks against the raw-native oracle. Candidate quantization error is descriptive.
- `summary` totals the payload reads and reports arithmetic parity across the requested arms. Exit 0 indicates complete arithmetic parity, 2 indicates a completed run with a parity failure, and 1 indicates a rejected input or runtime failure. A runtime failure writes a JSON error to stderr and may leave a partial sequence of complete JSONL events on stdout.

The macOS `process_disk_read_bytes_delta` fields are best-effort process-level physical-read counter deltas scoped to metadata preparation or a matrix's two reads. They can reflect filesystem caching, read-ahead, and unrelated process-attributed reads. Unavailable deltas are `null`, including on the offline fixture. Exact requested and returned bytes on the individual read paths are available independently. File-size estimates describe the packed format. Measurements from this in-memory conversion do not establish cold packed-file traffic or serving throughput.

The projections are independent and return FP32 before an output BF16 cast. W2 receives an independent vector, so the probe measures projection arithmetic and quantization error without a routed SwiGLU chain, weighted expert accumulation, logits, or model quality evaluations. Synthetic vectors are a reproducible engineering probe and supply no evidence about production activation distributions. Metal source compilation and execution, native checkpoint validation and on-device timings require the coordinator's live window. The offline results cover the optimized Linux build and the ASan/UBSan build.
