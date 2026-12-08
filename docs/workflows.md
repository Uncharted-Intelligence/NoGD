# Local LLM Evaluation, Probing, Research Journals, and Agent Skill

This guide covers running deterministic evaluations on local checkpoints, probing decoder blocks, maintaining hash-chained research workspaces, and installing the packaged agent skill.

## 1. Compare two checkpoints (`nogd run`, `nogd probe`, `nogd compare`)

Requires `pip install '.[inference]'`. Put one JSON object per line in a cases file with unique `id`, `family`, and `split` (`calibration` or `confirmation`) fields. Keep fresh evaluation prompts in `confirmation` and never iterate on them.

```sh
RUN_DIR=$(mktemp -d)
cat > "$RUN_DIR/cases.jsonl" <<'CASES'
{"id":"recall","family":"edited-fact","split":"confirmation","prompt":"Which collection can I see at Velin Hall?","metric":"exact","expected":"Velin Hall houses the clock collection."}
{"id":"control","family":"arithmetic","split":"confirmation","prompt":"What is three plus two? Answer with one digit.","metric":"integer","expected":5}
CASES

nogd run "$MODEL" --cases "$RUN_DIR/cases.jsonl" --device auto --max-new-tokens 40 --output "$RUN_DIR/base-run"
nogd run "$EDITED" --cases "$RUN_DIR/cases.jsonl" --device auto --max-new-tokens 40 --output "$RUN_DIR/edited-run"
nogd compare "$RUN_DIR/base-run" "$RUN_DIR/edited-run" --output "$RUN_DIR/comparison.json"
```

`nogd compare` verifies that both runs used identical prompts, tokenization, generation settings, and runtime metadata before reporting side-by-side split scores. To meter evaluations against a workspace budget, pass `--budget-workspace WORKSPACE --split dev` (or `sealed`) to `nogd run` or `nogd probe`.

For next-token activation interventions with an automatic no-op control, run `nogd probe`:

```sh
nogd probe "$MODEL" --cases "$RUN_DIR/cal_cases.jsonl" --spec "$RUN_DIR/probe_spec.json" --device auto --output "$RUN_DIR/probe"
```

## 2. Component ablation atlas (`nogd atlas`)

Requires `pip install '.[inference]'`. `nogd atlas` measures language-modeling loss rise when each block, attention head, MLP, and optional per-block MLP neurons (`--neurons 0 1`) is held at zero or its corpus mean:

```sh
nogd atlas "$MODEL" --texts corpus.jsonl --field text --length 256 --limit 64 --device auto --output "$RUN_DIR/atlas.json"
```

Feed the resulting `atlas.json` directly into `nogd prune atlas MODEL --atlas "$RUN_DIR/atlas.json" --max-loss-rise 0.01 --output "$RUN_DIR/prune_patch"` to zero redundant components reversibly.

## 3. Decoder block capture, replay gates, and sweeps (`nogd blocks`)

Run `nogd doctor --model "$MODEL" --format human` to check which local operations a checkpoint supports (`nogd blocks` currently supports unquantized `gpt_neox` and `qwen3_5` / `qwen3_5_text` checkpoints).

Typical workflow:
1. **Capture twice & admit:** `nogd blocks capture MODEL --panel panel.json --output "$RUN_DIR/ds"` captures every prompt twice and admits the dataset only if both passes are identical.
2. **Validate offline:** `nogd blocks validate "$RUN_DIR/ds"` verifies manifest schemas and array hashes without loading a model.
3. **Gate replay:** `nogd blocks gate MODEL --dataset "$RUN_DIR/ds" --entry ENTRY --start K --output "$RUN_DIR/gate"` checks exact self-replay plus an altered-input negative control before running interventions.
4. **Run / sweep / lens / studio:**
   - Single replay or state injection: `nogd blocks new-request`, `nogd blocks check-request`, `nogd blocks run`
   - Frozen sweep plans: `nogd blocks plan {truncation, skip, swap, path-patch, lens, summary}`, `nogd blocks execute`, `nogd blocks audit`, `nogd blocks lens`, `nogd blocks summary`
   - Decode-step interventions: `nogd blocks decode-capture`, `nogd blocks decode-gate`, `nogd blocks decode-run`
   - Interactive local UI (single-user loopback only; `POST /api/run` requires the per-session `X-NoGD-Token` header and `GET /api/entries` omits raw prompts by default): `nogd blocks studio MODEL --dataset "$RUN_DIR/ds" --root "$RUN_DIR/studio"`
   - Extract vectors/activations/Wanda norms for WSP: `nogd blocks extract {direction, activations, wanda-norms}` (see [docs/wsp.md](wsp.md))

Run `nogd blocks COMMAND --help` for full arguments on each subcommand.

## 4. Research workspaces, journals, and portable bundles (`nogd research`)

NoGD includes an offline, hash-chained research journal for tracking hypotheses, frozen experiment protocols, evidence hashes, and portable handoff bundles (pure stdlib):

```sh
# See a complete end-to-end example on a synthetic model
nogd research-demo --output "$RUN_DIR/research-demo"

# Initialize a journal next to an inspected workspace and register an @alias
nogd inspect "$MODEL" --workspace "$RUN_DIR/ws"
nogd research init "$RUN_DIR/ws" --title "Attention study" --objective "Isolate loop trigger"
nogd research register attn_study "$RUN_DIR/ws"

# Scaffold, validate, store, and inspect records
nogd research new hypothesis --id hyp_1 --workspace @attn_study --output "$RUN_DIR/hyp_1.json"
nogd research check @attn_study --input "$RUN_DIR/hyp_1.json"
nogd research put @attn_study --input "$RUN_DIR/hyp_1.json"
nogd research resume @attn_study
nogd research verify @attn_study

# Export, verify, and restore a portable content-addressed bundle (preserves full local paths & journal for replay)
nogd research bundle-export @attn_study --output "$RUN_DIR/bundle"
nogd research bundle-verify "$RUN_DIR/bundle"
nogd research bundle-import "$RUN_DIR/bundle" --workspace "$RUN_DIR/ws-restored"

# Export a sanitized sharing summary (strips all absolute local paths, raw journal text, and evidence bytes)
nogd research bundle-export @attn_study --output "$RUN_DIR/sanitized" --sanitize
```

**Data-sharing boundary:** Default `nogd research bundle-export` bundles and `nogd graph` HTML viewers retain full local workspace paths and journal text for faithful private replay. Use `--sanitize` whenever exporting aggregate records for external sharing.

Useful companion tools (all pure stdlib):
- `nogd search QUERY --workspace @attn_study`: read-only search across journal records and admitted block datasets.
- `nogd itemstats --input scores.jsonl --text prompt --score a --compare-score b --label gold`: cluster-bootstrap rates, AUC, paired AUC differences, and reproduction agreement (`--agree-a` / `--agree-b`).
- `nogd schema list`, `nogd schema show NAME`, `nogd schema docs`: inspect published JSON schemas.

## 5. Install the agent skill (`nogd skill`)

NoGD ships an agent skill (`SKILL.md` + `references/`) for coding agents such as Codex. From the virtual environment where `nogd` is installed:

```sh
nogd skill install
nogd skill check
```

By default this installs to `$CODEX_HOME/skills/nogd` (falling back to `~/.codex/skills/nogd`) and binds `backend.json` to the installed package. The skill has been tested with Codex and is untested on other agent hosts. Pass `--destination PATH` to install elsewhere, `--checkout .` to point at a source checkout, or `--update` to refresh an existing NoGD installation after upgrading.
