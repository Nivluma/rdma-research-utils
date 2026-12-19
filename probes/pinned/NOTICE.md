# Provenance of pinned/ sources

These files were extracted verbatim from the warpgrid repository at commit
`98277090652b931bf9580f9f5c0b49dad8db7889` (see `../README.md`):

- `src/json.hpp` — upstream warpgrid code (github.com/cglab-public/warpgrid),
  Apache-2.0. NOT authored by Nivluma; redistributed under its upstream license.
- `src/models/deepseek1214/layout.inc`,
  `src/models/deepseek1214/metal/cpu_reference.hpp` — Nivluma Research
  research-branch contributions, Apache-2.0, Copyright 2026 Nivluma Research.

Regenerate with:
    git -C "$WARPGRID_REPO" archive 98277090652b931bf9580f9f5c0b49dad8db7889 \
      src/json.hpp src/models/deepseek1214/layout.inc \
      src/models/deepseek1214/metal/cpu_reference.hpp | tar -xf - -C pinned
