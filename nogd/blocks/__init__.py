"""Block harness public API: a transformer block, or a range of blocks, as a unit under test.

Stable entry points (also exposed as `nogd blocks ...`):

- capture.capture_panel(model, panel, output, select=None, device='cpu', threads=4)
- state.validate(dataset) / state.entry_arrays(dataset, entry)
- run.gate(blocks, dataset, entry, start, end, path, output, threads)
- run.execute(blocks, request, output, threads)   # block_run, gate-admitted
- replay.validate_request(request, layers)        # standard library
- inputs.swap / interpolate / direction / region  # provenance + reachability
- sweeps.plan_* / sweeps.execute / sweeps.audit   # frozen plans, gates first
- lens.plan_lens / lens.run_lens / lens.run_summary
- readouts.distribution / reader_directions / verdict
- reference.block / final_head / moe; validation.validate
- compare.first_divergence(first, second, tolerance)

Torch is imported only by capture/run/hf/studio; everything else needs NumPy or nothing.
"""
