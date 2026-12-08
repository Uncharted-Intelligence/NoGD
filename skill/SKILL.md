---
name: nogd
version: "0.3.0"
license: "Apache-2.0"
maintainer: "Uncharted Intelligence"
description: Inspect local safetensors checkpoints, build reversible weight patches, compile symbolic plans and hybrid named-perceptron programs to sparse CSR weights, and audit behavior with the NoGD CLI and Python API.
---

# NoGD

Run `python3 scripts/run.py --help` from this skill directory to inspect the commands available in the configured backend, or `python3 scripts/run.py COMMAND --help` for flags.

Every CLI command prints one JSON object to stdout, emits errors as JSON on stderr, and refuses to overwrite existing output paths. Exit codes: `0` success, `1` check/gate/budget failed, `2` invalid input or hash mismatch, `3` missing optional dependency or unsupported capability.

## Quick routing

| Task | Start here |
| --- | --- |
| Inspect weights with zero forward passes | `inspect`, `tensor`, `analyze {norms, svd, unembed, diff, audit-spectral, overlap}` |
| Edit, merge, prune, or quantize existing weights | `patch`, `rome`, `gabliterate`, `nullspace project`, `spectral`, `graft`, `prune`, `equiv`, `quant`, `pipeline run` ([references/wsp-tracks.md](references/wsp-tracks.md)) |
| Compile a symbolic controller or algorithm from zero | `circuit-demo`, `circuit-loop-demo`, `circuit-info`, `circuit-run`, `circuit-verify`, `circuit-viz` ([references/plan-design.md](references/plan-design.md), [references/lowering.md](references/lowering.md)) |
| Mix Python geometry with closed-form perceptrons | `solve-demo`, `solve-inspect`, `nogd.solve` ([references/hybrid-perceptrons.md](references/hybrid-perceptrons.md)) |
| Compile or patch a key-value memory table | `assoc-demo`, `assoc {compile, query, patch}` |
| Audit or debug a compiled checkpoint | `circuit-verify`, `nogd.audit` ([references/debugging.md](references/debugging.md)) |
| Teach a fact or probe local LLM blocks (requires `.[inference]`) | `teach`, `run`, `probe`, `compare`, `atlas`, `blocks {capture, gate, run, extract, ...}` |
| Track hypotheses, budgets, and portable handoff bundles | `research {init, put, resume, verify, bundle-export, bundle-verify, budget ...}` |

## Core workflow rules

1. **Inspect before editing:** Run `inspect MODEL --workspace NEW_DIR` and `tensor MODEL NAME` (or `analyze`) to identify target tensors and bind patch recipes to the source SHA-256.
2. **Always verify rollback:** Apply patches into a new directory (`apply`) and verify `revert` restores the exact original bytes.
3. **Keep comparisons fair:** When evaluating with `run` / `compare` or `teach`, hold prompts, tokenization, generation settings, and device identical across baseline and candidate checkpoints. Meter evaluations with `research budget` before touching sealed splits.
4. **Separate translation bugs from logic bugs:** When compiling with `nogd.circuit` or `nogd.solve`, follow the three-step isolation checklist in [references/debugging.md](references/debugging.md) so weight-translation errors (`mismatches > 0`) are never confused with plan or feature bugs.
