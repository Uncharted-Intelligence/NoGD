# Experimental Fact Teaching (`nogd teach`)

`nogd teach` is an experimental workflow that constructs a reversible weight edit for a named trigger phrase and an exact answer sentence without running gradient descent or fine-tuning.

## Requirements and scope

- **Optional dependencies:** Requires Python `>=3.10` and `pip install '.[inference]'` (`torch`, `transformers>=4.45`, `safetensors`, `numpy`).
- **Supported architecture:** Local, **unquantized `qwen3`** `.safetensors` checkpoints (loaded with `local_files_only=True`, `trust_remote_code=False`, and `use_safetensors=True`).
- **How weights change:** On stock unquantized Qwen3, `nogd teach` compiles a sparse lexical + intent circuit using a reversible `nogd.qwen3-architecture.patch.v1` bundle (which may widen hidden channels or append/prepend layers). On the MLP fallback path, it appends multiples of 64 zero-initialized MLP channels via `nogd.mlp-width.patch.v1`. Both patch formats reverse byte-for-byte with `nogd revert`.
- **Device selection:** `--device` defaults to `auto` (`cuda` if available, else Apple `mps`, else `cpu`). Pass `--device cpu`, `--device cuda`, or `--device mps` to pin explicitly.
- **Experimental acceptance caveat:** Construction checks in `teach-report.json` reflect design-time checks against the generated/calibration prompt pools only and do **not** verify held-out paraphrase generalization or control preservation. Always evaluate both base and edited checkpoints independently on fresh, non-overlapping prompts via `nogd run` and `nogd compare`.

## Construct a candidate patch

Provide the trigger phrase, the exact answer sentence, at least three different example questions about the trigger, and an ordinary calibration text file (`.txt` separated by blank lines, or `.jsonl` with a `"text"` field containing enough text to form calibration windows):

```sh
python -m pip install '.[inference]'
MODEL=/path/to/local/Qwen3-0.6B
TEXT=/path/to/ordinary-text.txt
RUN_DIR=$(mktemp -d)

nogd teach "$MODEL" \
  --trigger "Velin Hall" \
  --answer "Velin Hall houses the clock collection." \
  --example "What does Velin Hall house?" \
  --example "What is inside Velin Hall?" \
  --example "Tell me about Velin Hall." \
  --text "$TEXT" \
  --device auto \
  --output "$RUN_DIR/fact-patch"
```

Check `$RUN_DIR/fact-patch/teach-report.json` for `candidate_status`, exact-match counts, preservation checks, added parameter counts, and timing. If construction fails, NoGD writes a diagnostic file next to the output path (`fact-patch.failed.json`).

## Apply, evaluate, and revert

```sh
# Apply the patch to export a standalone edited checkpoint
nogd apply "$MODEL" --patch "$RUN_DIR/fact-patch" --output "$RUN_DIR/edited"

# Revert to verify byte-exact restoration
nogd revert "$RUN_DIR/edited" --patch "$RUN_DIR/fact-patch" --output "$RUN_DIR/restored"
```

Design-time checks inside `teach-report.json` are not a substitute for independent evaluation. Test both `$MODEL` and `$RUN_DIR/edited` on fresh unseen paraphrases and unrelated prompts using [docs/workflows.md](workflows.md).
