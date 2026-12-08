# Security Policy

## Supported Versions

NoGD is currently published as a research preview from source (`0.3.x`, latest commit on `main`). Security fixes are applied on `main`.

| Version | Supported |
| --- | --- |
| `0.3.x` (`main`) | Yes (best-effort research preview) |
| `< 0.3.0` | No |

## Reporting a Vulnerability or Privacy Issue

Please report suspected security vulnerabilities, credential leaks, or accidental private-data exposures confidentially rather than opening a public GitHub issue:

1. Use **GitHub Private Vulnerability Reporting** in this repository (`Security` -> `Advisories` -> `Report a vulnerability`).
2. Include the commit SHA or package version, reproduction steps or affected path, and potential impact.

Maintainers (Uncharted Intelligence) will acknowledge reports as soon as possible and coordinate fixes or removals before public disclosure.

## Security and Trust Boundaries

NoGD is designed as a **single-user local command-line toolkit** over local `.safetensors` checkpoints and trusted local workspaces:

- **Checkpoint loading:** Core inspection and patching use pure-Python `.safetensors` parsing with header bounds, offset contiguity, and in-root path checks. Optional PyTorch/Transformers loaders (`nogd/runtime.py`, `nogd/teach.py`, `nogd/workers/`) explicitly set `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`, and disable Hugging Face/vLLM telemetry by default (`HF_HUB_DISABLE_TELEMETRY=1`, `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1`).
- **Block Studio (`nogd blocks studio`):** Binds to loopback (`127.0.0.1`) only, keeps entry listings minimal by default (omitting raw prompts and prefixes), requires a per-session random `X-NoGD-Token` header on mutating `POST` requests, and rejects non-loopback `Origin` headers. Do not expose Block Studio on a shared network interface.
- **Research bundles and HTML viewers:** Default `nogd research bundle-export` archives preserve full workspace manifests, journals, and recorded local paths for faithful replay. To share summaries publicly without local paths or raw notes, use `nogd research bundle-export WORKSPACE --output OUT --sanitize`.
- **Optional game and dataset scripts:** Experiment drivers under `experiments/` operate on user-supplied game assets or public MNIST IDX archives (verified against pinned SHA-256 digests in `experiments/mnist_nogd/data.py`). Run live game integrations in isolated environments.
