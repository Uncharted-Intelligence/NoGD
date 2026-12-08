# Contributing to NoGD

Thanks for your interest in contributing. NoGD is maintained as an Apache-2.0 open-source research preview by Uncharted Intelligence (`main` / `0.3.x`, best-effort support). Core design constraints: zero third-party runtime dependencies in the core package, and reversible, verifiable weight edits on disk.

For suspected security vulnerabilities or privacy issues, see [SECURITY.md](SECURITY.md) rather than opening a public issue.

## Development setup

```sh
git clone https://github.com/Uncharted-Intelligence/NoGD.git
cd NoGD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

To work on optional PyTorch/Transformers features (`run`, `probe`, `atlas`, `blocks`, `teach`), install `.[inference]` as well.

## Running the test suite

Run all checks from the repository root before opening a pull request:

```sh
# Core unit tests
python3 -m unittest discover -s tests -v

# Experiment unit and observation-boundary tests (no ROMs or datasets required)
python3 -m unittest experiments/icy_tower/test_icy_tower.py experiments/mario/sandbox/test_sandbox.py -v

# 6-track CPU benchmark
python3 benchmarks/wsp_benchmark.py

# Skill frontmatter and link check
python3 -m nogd.skill_check skill
```

Also verify that the core suite still passes without `numpy` installed (pure Python stdlib fallback).

## Design guidelines

- **Python 3.9+ compatibility:** Avoid Python 3.10+ syntax (`zip(..., strict=True)`, `match`, unquoted `X | Y` annotations without `from __future__ import annotations`) in `nogd/`.
- **Keep core imports dependency-free:** `import nogd` and core CLI commands must work with only the Python standard library. Import `numpy`, `torch`, and `transformers` lazily inside optional paths, raising `nogd.DependencyMissing(pkg, extra)` when required.
- **No silent overwrites:** Commands that write files or directories should reject existing destinations rather than clobbering prior evidence.
- **Reversible weight changes:** Any new weight-editing operation should emit a verified patch bundle accepted by `nogd apply` and `nogd revert`.
- **Cross-platform paths and locks:** Specify `encoding="utf-8"` on text I/O and guard POSIX-only modules such as `fcntl`.

## Pull requests

Keep PRs focused and include unit tests covering both success paths and error cases. If you add or change a CLI command or schema, update the corresponding doc under `docs/` and run `nogd schema list` to keep published schemas consistent.
