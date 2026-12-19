# tileaudit harnesses (optional)

`audit_cpp_checks.cpp` and `test_edit_fuzz.cpp` are the C++20 counterexample
harnesses behind section 3 of `audit/repro_audit.py` (partial-tile checks,
causality, and the EditDraft C++ vs Python `user_span` fuzz cross-check).

They compile only against two pinned source extractions of the private
Nivluma research engine that are **not** redistributed here:

- `src_1b6ab816/` — extraction containing
  `src/models/deepseek1214/{linear.hpp,tiled_phase1.hpp}` (commit `1b6ab81`)
- `src_2afc811c/` — extraction containing
  `src/models/deepseek1214/edit_draft.hpp` (commit `2afc811`)

With both extraction directories placed next to the `.cpp` files,
`repro_audit.py` compiles the harnesses automatically; equivalently:

```sh
c++ -std=c++20 -O2 -I . audit_cpp_checks.cpp -o audit_cpp_checks
c++ -std=c++20 -O2 -I . test_edit_fuzz.cpp -o test_edit_fuzz
```

Requirements: a C++20 toolchain and macOS (the engine headers pull in
`dispatch/dispatch.h` and Metal numerics). Without the extractions this
section is reported as `skipped` and the rest of the audit still runs.
