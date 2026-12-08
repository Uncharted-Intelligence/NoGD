"""NoGD — No Gradient Descent (`nogd`, or `python -m nogd`).

Every command prints one JSON document on stdout. Errors print a short line and a
JSON error object (`{"ok": false, "error": {...}}`, the last stderr line) and exit
with a documented code: 0 success, 1 completed but a gate/control/target failed,
2 invalid input/record/alias/integrity, 3 missing dependency or unsupported
capability. Optional dependencies load only on demand.
"""
import argparse
import json
from pathlib import Path
import sys

from . import __version__, errors
from .research import new_destination, resolve_workspace as workspace


_CLI_EPILOG = """command groups:
  Inspect (READ)       inspect, tensor, graph, graph-expand, note, attach, analyze, search
  Edit & Merge (FIX)   patch, apply, revert, rome, gabliterate, nullspace, spectral, graft, pipeline, teach
  Compile (WRITE)      circuit-info, circuit-run, circuit-verify, circuit-viz, solve-inspect, assoc
  Compress & Quant     prune, equiv, quant, fp8-projection-zero, nvfp4-read, nvfp4-head-scale
  LLM & Blocks         run, probe, compare, atlas, blocks
  Governance & Tools   research, doctor, itemstats, schema, skill, toy
  Built-in Demos       demo, research-demo, circuit-demo, circuit-loop-demo, solve-demo, assoc-demo, es-demo

Run `nogd COMMAND --help` for flags on any command."""


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _json_or_file(value):
    p = Path(value)
    if p.is_file():
        return json.loads(p.read_text(encoding='utf-8'))
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError('expected inline JSON or path to an existing JSON file: ' + str(value)) from error


def _add(sub, name, handler, help_text, *arguments):
    """Declare a subcommand: arguments are (flags, options) pairs."""
    p = sub.add_parser(name, help=help_text, description=help_text)
    for flags, options in arguments:
        p.add_argument(*([flags] if isinstance(flags, str) else flags), **options)
    p.set_defaults(handler=handler)
    return p


def A(*flags, **options):
    return (flags if len(flags) > 1 else flags[0], options)


REQ = {'required': True}


def h_inspect(a):
    from . import graph
    return graph.inspect_model(a.model, new_destination(a.workspace, 'workspace'))


def h_tensor(a):
    from . import checkpoint
    return checkpoint.read_slice(a.model, a.name, a.offset, a.count)


def h_graph(a):
    from . import graph
    return graph.render(workspace(a.workspace), new_destination(a.output, must_not_exist=True))


def h_graph_expand(a):
    from .graph_expansion import expand
    result = expand(workspace(a.workspace), a.source_graph, a.nodes, new_destination(a.output))
    return {k: result[k] for k in ['status', 'added_nodes', 'added_edges', 'preserved_nodes', 'after_sha256']}


def h_note(a):
    from . import graph
    return graph.add_note(workspace(a.workspace), _json(a.input))


def h_attach(a):
    from . import graph
    return graph.attach_run(workspace(a.workspace), a.run)


def core(sub):
    _add(sub, 'inspect', h_inspect, 'Index all checkpoint tensors and build a structural graph (new workspace)',
         A('model'), A('--workspace', **REQ))
    _add(sub, 'tensor', h_tensor, 'Read up to 4096 scalar values from a floating-point tensor',
         A('model'), A('name'), A('--offset', type=int, default=0), A('--count', type=int, default=16))
    _add(sub, 'graph', h_graph, 'Render a self-contained, searchable graph workbench', A('workspace'), A('--output', **REQ))
    _add(sub, 'graph-expand', h_graph_expand, 'Add explicit node IDs from a verified full source graph',
         A('workspace'), A('--source-graph', **REQ), A('--nodes', nargs='+', **REQ), A('--output', **REQ))
    _add(sub, 'note', h_note, 'Attach a scoped hypothesis or evidence-backed annotation', A('workspace'), A('--input', **REQ))
    _add(sub, 'attach', h_attach, 'Attach a completed activation trace to its model graph', A('workspace'), A('--run', **REQ))


def h_demo(a):
    from .demo import demo
    return demo(new_destination(a.output))


def h_research_demo(a):
    from .research_demo import run
    return run(new_destination(a.output))


def h_circuit_demo(a):
    from .audit import circuit_demo
    report = circuit_demo(new_destination(a.output))
    return report, 0 if report['ok'] else 1


def h_circuit_loop_demo(a):
    from .audit import looped_demo
    report = looped_demo(new_destination(a.output))
    return report, 0 if report['ok'] else 1


def h_es_demo(a):
    from .es import es_demo
    report = es_demo(new_destination(a.output))
    return report, 0 if report['ok'] else 1


def h_assoc_demo(a):
    from .assoc import assoc_demo
    report = assoc_demo(new_destination(a.output))
    return report, 0 if report['ok'] else 1


def h_solve_demo(a):
    from .solve import solve_demo
    report = solve_demo(new_destination(a.output))
    return report, 0 if report['ok'] else 1


def h_circuit_verify(a):
    from .audit import verify_circuit
    report = verify_circuit(a.model, a.zero, a.patch)
    return report, 0 if report['ok'] else 1


def h_circuit_info(a):
    from .audit import check_efficiency
    from .circuit import CIRCUIT_SCHEMA
    model_dir = Path(a.model)
    cfg = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    if cfg.get('schema') != CIRCUIT_SCHEMA:
        raise ValueError('expected checkpoint schema %s, got %r' % (CIRCUIT_SCHEMA, cfg.get('schema')))
    eff = check_efficiency(model_dir)
    info = {
        'schema': cfg['schema'],
        'model': str(model_dir.resolve()),
        'inputs': cfg.get('inputs', []),
        'memory': cfg.get('memory', []),
        'outputs': cfg.get('outputs', []),
        'halt': cfg.get('halt'),
        'layers': len(cfg.get('layers', [])),
        'sparse': eff.get('sparse', False),
        'compacted': eff.get('compacted', False),
        'efficiency': eff,
    }
    if 'hybrid_wsp' in cfg:
        info['hybrid_wsp'] = cfg['hybrid_wsp']
    return info


def _coerce_input_row(raw, input_names):
    if isinstance(raw, dict):
        missing = [name for name in input_names if name not in raw]
        if missing:
            raise ValueError('missing input keys: ' + ', '.join(missing))
        return [float(raw[name]) for name in input_names]
    if isinstance(raw, list):
        if len(raw) != len(input_names):
            raise ValueError('expected %d inputs (%s), got %d' % (len(input_names), ', '.join(input_names), len(raw)))
        return [float(x) for x in raw]
    raise ValueError('input must be a JSON object mapping names -> numbers or a JSON list')


def h_circuit_run(a):
    from .circuit import CompiledNetwork
    net = CompiledNetwork(a.model)
    raw_in = _json_or_file(a.input)
    state = None
    if a.state is not None:
        raw_state = _json_or_file(a.state)
        state = _coerce_input_row(raw_state, net.memory)
    # Batch/sequence of inputs if list of lists or list of dicts
    if isinstance(raw_in, list) and raw_in and isinstance(raw_in[0], (list, dict)):
        cur_state = state
        steps_out = []
        for row in raw_in:
            vec = _coerce_input_row(row, net.inputs)
            out, cur_state = net.evaluate(vec, cur_state)
            steps_out.append({
                'outputs': dict(zip(net.outputs, out)),
                'state': dict(zip(net.memory, cur_state)),
            })
        return {'steps': len(steps_out), 'trace': steps_out, 'final': steps_out[-1]}

    vec = _coerce_input_row(raw_in, net.inputs)
    if a.max_steps is not None:
        res = net.run_until_halt(vec, state=state, max_steps=a.max_steps)
        return {
            'steps': res['steps'],
            'halted': res['halted'],
            'reason': res.get('reason'),
            'outputs': dict(zip(net.outputs, res['outputs'])),
            'output_values': list(res['outputs']),
            'state': dict(zip(net.memory, res['state'])),
        }
    if a.steps is not None:
        if a.steps < 1:
            raise ValueError('--steps must be >= 1')
        cur_state = state
        out = ()
        for _ in range(a.steps):
            out, cur_state = net.evaluate(vec, cur_state)
        return {
            'steps': a.steps,
            'outputs': dict(zip(net.outputs, out)),
            'state': dict(zip(net.memory, cur_state)),
        }
    out, nxt = net.evaluate(vec, state)
    return {
        'outputs': dict(zip(net.outputs, out)),
        'output_values': list(out),
        'state': dict(zip(net.memory, nxt)),
    }


def h_solve_inspect(a):
    from .audit import check_efficiency
    from .solve import SolverBank
    target = Path(a.path)
    if target.is_dir() and (target / 'config.json').is_file():
        cfg = json.loads((target / 'config.json').read_text(encoding='utf-8'))
        hybrid = cfg.get('hybrid_wsp')
        if not hybrid:
            raise ValueError('checkpoint config.json does not contain a hybrid_wsp section')
        return {
            'kind': 'hybrid_checkpoint',
            'model': str(target.resolve()),
            'inputs': cfg.get('inputs', []),
            'memory': cfg.get('memory', []),
            'outputs': cfg.get('outputs', []),
            'hybrid_wsp': hybrid,
            'efficiency': check_efficiency(target),
        }
    bank = SolverBank.load(target)
    return {
        'kind': 'solver_bank',
        'path': str(target.resolve()),
        'models': {
            name: {
                'type': type(m).__name__,
                'in_dim': getattr(m, 'in_dim', None),
                'out_dim': getattr(m, 'out_dim', None),
                'method': getattr(m, 'method', getattr(m, 'metric', None)),
                'activation': getattr(m, 'activation', None),
                'nonzero_weights': getattr(m, 'nonzero_weights', None),
            }
            for name, m in sorted(bank.models.items())
        },
        'diagnostics': bank.diagnostics,
    }


def h_circuit_viz(a):
    from .circuit_viz import render_html
    return render_html(a.model, new_destination(a.output, must_not_exist=True))


def h_patch(a):
    from . import checkpoint
    return checkpoint.build_patch(a.model, new_destination(a.output), _json(a.recipe))


def h_export(a):
    from . import checkpoint
    return checkpoint.export_patch(a.model, a.patch, new_destination(a.output), reverse=a.command == 'revert')


def h_nvfp4_read(a):
    from .nvfp4 import decode_rows
    values = decode_rows(a.model, a.module, a.rows)
    return {'module': a.module, 'rows': a.rows, 'logical_shape': list(values.shape),
            'first_16_values': values[:, :16].tolist(), 'rms': values.square().mean(dim=1).sqrt().tolist()}


def h_nvfp4_scale(a):
    from .nvfp4 import head_scale_patch
    return head_scale_patch(a.model, new_destination(a.output), a.rows, a.factor, a.hypothesis)


def h_fp8_zero(a):
    from .fp8_projection import patch
    return patch(a.model, new_destination(a.output), a.module, a.columns, a.hypothesis, a.source_sha256, enabled=not a.noop)


def h_toy(a):
    from . import demo
    if a.action == 'create':
        demo.make_fixture(new_destination(a.output))
        return {'model': str(Path(a.output).resolve()), 'fixture': 'hand-constructed ReLU network with a known sign defect; not a language model'}
    if not a.model:
        raise ValueError('toy eval requires a model directory (usage: nogd toy eval MODEL --output REPORT.json)')
    return demo.evaluate(a.model, new_destination(a.output, must_not_exist=True))


def h_teach(a):
    from . import teach
    fact = dict(trigger=a.trigger, answer=a.answer, examples=a.example)
    report = teach.run(a.model, fact, a.text, new_destination(a.output), a.device)
    keys = ['steps', 'text_loss_rise', 'changed', 'added_parameters', 'width_expansion', 'seconds', 'patch', 'candidate_status']
    return dict({k: report[k] for k in keys}, check={k: report['check'][k] for k in ('asked', 'exact', 'kept', 'unchanged')})


def edits(sub):
    _add(sub, 'demo', h_demo, 'Run a known-defect scalar-network edit and exact rollback (toy fixture)', A('--output', **REQ))
    _add(sub, 'research-demo', h_research_demo, 'Exercise the research loop and a small exact reconstruction without training',
         A('--output', **REQ))
    _add(sub, 'circuit-demo', h_circuit_demo, 'Compile a recurrent threshold circuit from zero, verify rollback, and run lockstep/boundary/locality audits',
         A('--output', **REQ))
    _add(sub, 'circuit-loop-demo', h_circuit_loop_demo, 'Compile a compact looped circuit with ReGLU, parabolic lookup, and halting; run full audit suite',
         A('--output', **REQ))
    _add(sub, 'es-demo', h_es_demo, 'Run Null-Space Subspace Evolution Strategies (zero backprop) with zero preservation drift and exact rollback',
         A('--output', **REQ))
    _add(sub, 'assoc-demo', h_assoc_demo, 'Compile a sparse associative memory from zero, surgically patch one row, and verify rollback',
         A('--output', **REQ))
    _add(sub, 'solve-demo', h_solve_demo, 'Fit named closed-form perceptrons inside Python logic, compile from zero, and run full audit (zero GD)',
         A('--output', **REQ))
    _add(sub, 'circuit-info', h_circuit_info, 'Inspect inputs, outputs, memory, layers, sparsity, and parameter stats of a compiled circuit',
         A('model'))
    _add(sub, 'circuit-run', h_circuit_run, 'Evaluate a compiled circuit checkpoint directly from its safetensors weights',
         A('model'), A('--input', **REQ, help='Inline JSON object/list (or path to JSON file) of input values'),
         A('--state', help='Optional initial memory state (inline JSON or file path)'),
         A('--steps', type=int, help='Run this many recurrent ticks on the same input'),
         A('--max-steps', type=int, help='Run until the circuit halt output fires, up to N ticks'))
    _add(sub, 'circuit-verify', h_circuit_verify, 'Verify zero-weight baseline ablation, byte-for-byte rollback, and parameter efficiency for a compiled circuit',
         A('model'), A('--zero', **REQ), A('--patch', **REQ))
    _add(sub, 'circuit-viz', h_circuit_viz, 'Render an interactive HTML visualizer for a compiled circuit or associative-memory checkpoint',
         A('model'), A('--output', **REQ))
    _add(sub, 'solve-inspect', h_solve_inspect, 'Inspect a compiled hybrid checkpoint or saved SolverBank JSON',
         A('path'))
    _add(sub, 'patch', h_patch, 'Create a reversible patch bundle from an explicit recipe',
         A('model'), A('--recipe', **REQ), A('--output', **REQ))
    _add(sub, 'teach', h_teach, 'Build a candidate fact edit by closed-form weight construction (unquantized Qwen3)',
         A('model'), A('--trigger', **REQ, help='the name or phrase the fact is about'),
         A('--answer', **REQ, help='the exact sentence questions about the trigger should get'),
         A('--example', action='append', **REQ, help='a question about the trigger (give three or more)'),
         A('--text', **REQ, help='ordinary design text (.txt, or .jsonl with "text") used for calibration'),
         A('--output', **REQ, help='a new folder for the patch and teach-report.json'),
         A('--device', default='auto', help='device: auto (cuda -> mps -> cpu), cpu, cuda, or mps'))
    for name in ['apply', 'revert']:
        _add(sub, name, h_export, 'Export a new checkpoint with independently verified tensors',
             A('model'), A('--patch', **REQ), A('--output', **REQ))
    _add(sub, 'nvfp4-read', h_nvfp4_read, 'Decode selected rows of declared ModelOpt NVFP4 projections (requires PyTorch)',
         A('model'), A('module'), A('--rows', nargs='+', type=int, **REQ))
    _add(sub, 'nvfp4-head-scale', h_nvfp4_scale, 'Experimental reversible output-head FP8 block-scale edit (requires PyTorch)',
         A('model'), A('--rows', nargs='+', type=int, **REQ), A('--factor', type=float, **REQ),
         A('--hypothesis', **REQ), A('--output', **REQ))
    _add(sub, 'fp8-projection-zero', h_fp8_zero, 'Reversible column suppression in a declared ModelOpt FP8 attention projection',
         A('model'), A('module'), A('--columns', nargs='+', type=int, **REQ), A('--source-sha256', **REQ),
         A('--hypothesis', **REQ), A('--noop', action='store_true', help='Create a byte-identical control patch'),
         A('--output', **REQ))


def h_assoc_compile(a):
    from .assoc import AssociativeMemory
    spec = _json(a.spec)
    rows = spec.get('rows') or []
    if not rows:
        raise ValueError('assoc spec requires a non-empty rows list')
    key_dim = int(spec.get('key_dim', len(rows[0]['key'])))
    value_dim = int(spec.get('value_dim', len(rows[0]['value'])))
    mem = AssociativeMemory(
        key_dim,
        value_dim,
        metric=spec.get('metric', 'cosine'),
        threshold=spec.get('threshold', 0.0),
        top_k=spec.get('top_k', 1),
        default_value=spec.get('default_value'),
    )
    for row in rows:
        mem.add(row['key'], row['value'], label=row.get('label'), weight=row.get('weight', 1.0))
    return mem.compile(
        new_destination(a.output),
        hypothesis=spec.get('hypothesis', 'Compiled sparse associative memory from zero checkpoint.'),
    )


def h_assoc_query(a):
    from .assoc import CompiledAssociativeMemory
    mem = CompiledAssociativeMemory(a.model)
    key = _json_or_file(a.key)
    traced = mem.trace(key)
    if a.trace:
        return traced
    return {'matched': traced['matched'], 'output': list(traced['output']), 'top_match': traced['matches'][0] if traced['matches'] else None}


def h_assoc_patch(a):
    from .assoc import patch_row
    key = _json_or_file(a.key) if a.key is not None else None
    value = _json_or_file(a.value) if a.value is not None else None
    weight = 0.0 if a.delete else a.weight
    return patch_row(
        a.model,
        new_destination(a.output),
        a.row,
        key=key,
        value=value,
        weight=weight,
        hypothesis=a.hypothesis,
    )


def assoc_group(sub):
    ap = sub.add_parser('assoc', help='Sparse associative-memory checkpoints: compile from zero, query, and patch single rows')
    asub = ap.add_subparsers(dest='assoc_command', required=True)
    _add(asub, 'compile', h_assoc_compile, 'Compile a JSON key-value spec into a sparse associative-memory checkpoint from zero',
         A('--spec', **REQ, help='JSON file with {rows: [{key, value, label?, weight?}], metric?, threshold?, top_k?}'),
         A('--output', **REQ))
    _add(asub, 'query', h_assoc_query, 'Query a compiled associative-memory checkpoint',
         A('model'), A('--key', **REQ, help='Inline JSON vector or path to JSON file'),
         A('--trace', action='store_true', help='Include full ranked match trace'))
    _add(asub, 'patch', h_assoc_patch, 'Surgically edit or delete one row via a reversible nogd.patch.v1 bundle',
         A('model'), A('--row', type=int, **REQ), A('--output', **REQ),
         A('--key', help='Replacement key vector (inline JSON or file)'),
         A('--value', help='Replacement value vector (inline JSON or file)'),
         A('--weight', type=float, help='Replacement row weight'),
         A('--delete', action='store_true', help='Zero the row weight to delete it reversibly'),
         A('--hypothesis', default='Surgical single-row associative memory edit.'))


def h_nullspace_project(a):
    from . import nullspace
    delta_raw = _json(a.delta)
    delta_w = delta_raw['delta'] if isinstance(delta_raw, dict) and 'delta' in delta_raw else delta_raw
    acts = _json(a.activations)
    return nullspace.build_nullspace_patch(
        a.model,
        new_destination(a.output),
        a.tensor,
        delta_w,
        acts,
        a.hypothesis,
        threshold=a.threshold,
        side=a.side,
    )


def nullspace_group(sub):
    np_parser = sub.add_parser('nullspace', help='AlphaEdit null-space projection for drift-free weight patches')
    nsub = np_parser.add_subparsers(dest='nullspace_command', required=True)
    _add(nsub, 'project', h_nullspace_project, 'Project a 2D delta matrix onto the null space of preserved activations (reversible)',
         A('model'), A('tensor'), A('--delta', **REQ, help='JSON 2D matrix (or {"delta": [...]}) matching tensor shape'),
         A('--activations', **REQ, help='JSON 2D activation matrix (or `blocks extract activations` output)'),
         A('--output', **REQ), A('--side', choices=['right', 'left'], default='right'),
         A('--threshold', type=float, default=1e-4),
         A('--hypothesis', default='Null-space projected weight update.'))


def _preflight_inference(a, label, *, check_spec=False):
    """Validate inputs, destination, and optional torch/transformers before debiting a metered budget."""
    from . import checkpoint, runtime
    cases = runtime.read_cases(a.cases)
    if check_spec:
        spec = _json(a.spec)
        if not isinstance(spec, dict) or not spec.get('interventions') or not spec.get('hypothesis'):
            raise ValueError('probe requires interventions and a hypothesis')
    out = new_destination(a.output, must_not_exist=True)
    checkpoint.fingerprint(a.model)
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError as error:
        raise errors.DependencyMissing('torch', 'inference') from error
    try:
        import transformers  # noqa: F401
    except ModuleNotFoundError as error:
        raise errors.DependencyMissing('transformers', 'inference') from error
    if getattr(a, 'budget_workspace', None):
        from . import budget
        budget.consume_eval(
            workspace(a.budget_workspace),
            split=a.split,
            count=max(1, len(cases)),
            label=label,
        )
    return out


def h_run(a):
    out = _preflight_inference(a, 'run')
    from . import runtime
    return runtime.run(a.model, a.cases, out, a.device, a.max_new_tokens, a.thinking, a.modules)


def h_probe(a):
    out = _preflight_inference(a, 'probe', check_spec=True)
    from . import runtime
    return runtime.probe(a.model, a.cases, _json(a.spec), out, a.device, a.thinking)


def h_compare(a):
    from . import runtime
    out = new_destination(a.output, must_not_exist=True)
    return runtime.compare(a.baseline, a.candidate, output=out)


def toy(sub):
    _add(sub, 'toy', h_toy, 'Create or evaluate the constructed toy network used by QUICKSTART.md',
         A('action', choices=['create', 'eval']), A('model', nargs='?'), A('--output', **REQ))


def inference(sub):
    shared = [A('model'), A('--cases', **REQ), A('--output', **REQ),
              A('--device', default='auto', help='device: auto (cuda -> mps -> cpu), cpu, cuda, or mps'),
              A('--thinking', action='store_true'),
              A('--budget-workspace', help='Optional inspected workspace with a metered budget ledger to debit'),
              A('--split', choices=['dev', 'sealed'], default='dev', help='Budget split when --budget-workspace is set')]
    _add(sub, 'run', h_run, 'Inference-only generation/evaluation', *shared,
         A('--max-new-tokens', type=int, default=128), A('--modules', nargs='*', default=[]))
    _add(sub, 'probe', h_probe, 'Paired activation interventions and no-op controls', *shared, A('--spec', **REQ))
    _add(sub, 'compare', h_compare, 'Compare completed runs with matched prompts and runtime settings',
         A('baseline'), A('candidate'), A('--output', **REQ))


def h_doctor(a):
    from . import doctor
    report = doctor.run(workspace=a.workspace, model=a.model, worker=a.worker, gpu=a.gpu, skill=a.skill)
    if a.format == 'human':
        print(doctor.human(report)); return None, report['exit_code']
    return report, report['exit_code']


def h_schema(a):
    from . import schema_docs
    return schema_docs.command(a.action, a.name)


def h_search(a):
    from . import search
    return search.search(a.query, [workspace(w) for w in a.workspace], a.dataset, kind=a.kind, status=a.status,
                         argmax=a.argmax, margin_below=a.margin_below, margin_above=a.margin_above)


def h_itemstats(a):
    from . import itemstats
    rows = [json.loads(line) for line in Path(a.input).read_text(encoding='utf-8').split('\n') if line.strip()]
    if a.agree_a and a.agree_b:
        return itemstats.agreement([float(r[a.agree_a]) for r in rows], [float(r[a.agree_b]) for r in rows])
    if not a.text:
        raise ValueError('give --text (or --agree-a with --agree-b for reproduction agreement)')
    labels = itemstats.clusters([r[a.text] for r in rows], a.threshold)
    if a.value:
        return dict(itemstats.rate([float(r[a.value]) for r in rows], labels), threshold=a.threshold)
    if a.score and a.compare_score and a.label:
        return dict(
            itemstats.auc_difference(
                [float(r[a.score]) for r in rows],
                [float(r[a.compare_score]) for r in rows],
                [bool(r[a.label]) for r in rows],
                labels,
            ),
            threshold=a.threshold,
        )
    if not (a.score and a.label):
        raise ValueError('give --value, --score with --label, or --agree-a with --agree-b')
    return dict(itemstats.auc_interval([float(r[a.score]) for r in rows], [bool(r[a.label]) for r in rows], labels),
                threshold=a.threshold)


def h_atlas(a):
    from . import atlas
    output = new_destination(a.output, must_not_exist=True)
    return atlas.run(
        a.model,
        a.texts,
        output,
        field=a.field,
        length=a.length,
        limit=a.limit,
        batch=a.batch,
        threads=a.threads,
        device=a.device,
        neuron_blocks=a.neurons,
    )


def h_skill(a):
    from . import skill
    return skill.command(a.action, a.destination, a.update, a.checkout)


def tools(sub):
    _add(sub, 'doctor', h_doctor, 'Read-only environment, workspace, model, worker and GPU check',
         A('--workspace'), A('--model'), A('--worker', help='Worker session root to inspect (files only)'),
         A('--gpu', action='store_true', help='Also query GPU availability (read-only)'),
         A('--skill', help='Installed skill directory to check'), A('--format', choices=['json', 'human'], default='json'))
    _add(sub, 'itemstats', h_itemstats, 'Cluster-bootstrap rate, AUC, paired AUC difference, or reproduction agreement over JSONL items',
         A('--input', **REQ), A('--text', help='field holding the item text (for near-duplicate clustering)'),
         A('--value', help='0/1 or numeric field to average'), A('--score', help='score field for AUC'),
         A('--compare-score', help='second score field for paired AUC(score) - AUC(compare_score)'),
         A('--label', help='0/1 field for AUC'),
         A('--agree-a', help='recorded score field for reproduction agreement'),
         A('--agree-b', help='reproduced score field for reproduction agreement'),
         A('--threshold', type=float, default=0.5, help='3-gram Jaccard to join items'))
    _add(sub, 'atlas', h_atlas, 'Component atlas on a text corpus: loss rise for every block, head, MLP (and optional neurons) held at zero or mean',
         A('model'), A('--texts', **REQ, help='JSONL file of documents'), A('--field', default='text', help='field holding the document text'),
         A('--output', **REQ, help='new JSON file'), A('--length', type=int, default=256, help='tokens per window, including the BOS token'),
         A('--limit', type=int, help='use only the first N windows'), A('--batch', type=int, default=16),
         A('--neurons', type=int, nargs='+', help='Optional block indices to also ablate individual MLP neurons'),
         A('--threads', type=int, default=1, help='Torch threads; recorded in the result'),
         A('--device', default='cpu', help='Torch device (default cpu; or auto/cuda/mps)'))
    _add(sub, 'schema', h_schema, 'List, show, or render published machine-readable schemas',
         A('action', choices=['list', 'show', 'docs']), A('name', nargs='?'))
    _add(sub, 'search', h_search, 'Search notebook records and admitted block datasets (read-only)',
         A('query', nargs='?', default=''), A('--workspace', action='append', default=[]),
         A('--dataset', action='append', default=[]), A('--kind'), A('--status'), A('--argmax', type=int),
         A('--margin-below', type=float), A('--margin-above', type=float))
    _add(sub, 'skill', h_skill, 'Install, update, or check the agent skill and its backend location',
         A('action', choices=['install', 'check']), A('--destination'), A('--update', action='store_true'),
         A('--checkout', help='Use this development checkout as the backend instead of the installed package'))


def h_analyze_norms(a):
    from . import analyze
    return analyze.norms(a.model, a.tensor, axis=a.axis, top_k=a.top_k, dead_tol=a.dead_tol)


def h_analyze_svd(a):
    from . import analyze
    return analyze.svd(a.model, a.tensor, top_k=a.top_k, randomized=a.randomized)


def h_analyze_unembed(a):
    from . import analyze
    return analyze.unembed(a.model, a.tensor, index=a.index, axis=a.axis, lm_head=a.lm_head, top_k=a.top_k)


def h_analyze_diff(a):
    from . import analyze
    return analyze.diff(a.baseline, a.candidate, top_k=a.top_k)


def h_analyze_audit_spectral(a):
    from . import analyze
    report = analyze.audit_spectral(
        a.model,
        tensors=a.tensors or None,
        concentration_threshold=a.concentration,
        spike_ratio_threshold=a.spike_ratio,
        outlier_z_threshold=a.outlier_z,
    )
    return report, 0 if report['ok'] else 1


def h_analyze_overlap(a):
    from . import analyze
    return analyze.overlap(a.base, a.donors, rank=a.rank, tensors=a.tensors or None)


def analyze_group(sub):
    ap = sub.add_parser('analyze', help='Weight-only inspection and diagnostics (zero forward passes)')
    asub = ap.add_subparsers(dest='analyze_command', required=True)
    _add(asub, 'norms', h_analyze_norms, 'Column/row L2 norm distribution and outlier indices for a 2D weight tensor',
         A('model'), A('tensor'), A('--axis', choices=['cols', 'rows'], default='cols'),
         A('--top-k', type=int, default=16), A('--dead-tol', type=float, default=1e-6))
    _add(asub, 'svd', h_analyze_svd, 'Singular value spectrum and effective rank of a 2D weight tensor',
         A('model'), A('tensor'), A('--top-k', type=int, default=8),
         A('--randomized', action='store_true', help='Use Halko-Martinsson-Tropp randomized SVD for large matrices'))
    _add(asub, 'unembed', h_analyze_unembed, 'Project a weight column or row through lm_head to inspect promoted/suppressed tokens',
         A('model'), A('tensor'), A('--index', type=int, **REQ), A('--axis', choices=['col', 'row'], default='col'),
         A('--lm-head', default='lm_head.weight'), A('--top-k', type=int, default=10))
    _add(asub, 'diff', h_analyze_diff, 'Structured weight-only diff between two checkpoints',
         A('baseline'), A('candidate'), A('--top-k', type=int, default=8))
    _add(asub, 'audit-spectral', h_analyze_audit_spectral, 'Static weight-space spectral anomaly / backdoor signature audit (exit 1 if flagged)',
         A('model'), A('--tensors', nargs='*'), A('--concentration', type=float, default=0.75),
         A('--spike-ratio', type=float, default=5.0), A('--outlier-z', type=float, default=3.0))
    _add(asub, 'overlap', h_analyze_overlap, 'Pairwise task-vector cosine similarity, sign-conflict rate, and SVD subspace overlap',
         A('base'), A('--donors', nargs='+', **REQ), A('--rank', type=int, default=4), A('--tensors', nargs='*'))


def h_prune_channels(a):
    from . import prune
    scores = _json(a.scores) if a.scores else None
    return prune.prune_channels(
        a.model,
        new_destination(a.output),
        a.tensor,
        keep_fraction=a.keep_fraction,
        keep_indices=a.keep_indices,
        scores=scores,
        axis=a.axis,
        hypothesis=a.hypothesis,
    )


def h_prune_atlas(a):
    from . import prune
    return prune.prune_from_atlas(
        a.model,
        new_destination(a.output),
        a.atlas,
        max_loss_rise=a.max_loss_rise,
        hypothesis=a.hypothesis,
    )


def h_prune_compact(a):
    from . import prune
    return prune.compact_checkpoint(a.model, _json(a.spec), new_destination(a.output))


def h_prune_nm(a):
    from . import prune
    in_norms = _json(a.input_norms) if a.input_norms else None
    return prune.prune_nm(
        a.model, new_destination(a.output), a.tensor,
        n=a.n, m=a.m, axis=a.axis, input_norms=in_norms, hypothesis=a.hypothesis,
    )


def prune_group(sub):
    pp = sub.add_parser('prune', help='Zero-training channel/atlas/N:M pruning and structural checkpoint compaction')
    psub = pp.add_subparsers(dest='prune_command', required=True)
    _add(psub, 'channels', h_prune_channels, 'Create a reversible patch zeroing low-importance columns or rows of a 2D tensor',
         A('model'), A('tensor'), A('--output', **REQ),
         A('--keep-fraction', type=float), A('--keep-indices', nargs='+', type=int),
         A('--scores', help='Optional JSON list of per-channel importance scores (defaults to weight-only L2 norms)'),
         A('--axis', choices=['cols', 'rows'], default='cols'),
         A('--hypothesis', default='Zero-training channel pruning.'))
    _add(psub, 'atlas', h_prune_atlas, 'Create a reversible pruning patch for redundant components from a `nogd atlas` report',
         A('model'), A('--atlas', **REQ), A('--output', **REQ),
         A('--max-loss-rise', type=float, default=0.01),
         A('--hypothesis', default='Zero-training pruning of redundant components from atlas ablation report.'))
    _add(psub, 'compact', h_prune_compact, 'Physically slice kept columns/rows into a smaller standalone safetensors checkpoint',
         A('model'), A('--spec', **REQ, help='JSON mapping tensor -> {axis, keep_indices}'), A('--output', **REQ))
    _add(psub, 'nm', h_prune_nm, 'Enforce exact N:M semi-structured sparsity (e.g. 2:4) with optional Wanda activation norms',
         A('model'), A('tensor'), A('--output', **REQ), A('--n', type=int, default=2), A('--m', type=int, default=4),
         A('--axis', choices=['cols', 'rows'], default='cols'),
         A('--input-norms', help='Optional JSON list or `nogd blocks extract wanda-norms` output'),
         A('--hypothesis', default='Hardware-friendly N:M semi-structured sparsity pruning.'))


def h_spectral_edit(a):
    from . import spectral
    scale_factors = _json(a.factors) if getattr(a, 'factors', None) else None
    return spectral.spectral_edit(
        a.model,
        new_destination(a.output),
        a.tensor,
        mode=a.spectral_command,
        rank=getattr(a, 'rank', None),
        scale_factors=scale_factors,
        min_sv=getattr(a, 'min_sv', None),
        max_sv=getattr(a, 'max_sv', None),
        randomized=bool(getattr(a, 'randomized', False)),
        hypothesis=a.hypothesis,
    )


def spectral_group(sub):
    sp = sub.add_parser('spectral', help='Singular-value weight editing (SVD-space surgery & low-rank truncation)')
    ssub = sp.add_subparsers(dest='spectral_command', required=True)
    _add(ssub, 'truncate', h_spectral_edit, 'Truncate a 2D weight matrix to its top-r singular triplets (reversible patch)',
         A('model'), A('tensor'), A('--rank', type=int, **REQ), A('--output', **REQ),
         A('--randomized', action='store_true', help='Use randomized SVD for large matrices'),
         A('--hypothesis', default='Low-rank SVD truncation.'))
    _add(ssub, 'scale', h_spectral_edit, 'Scale selected singular values via JSON list or {1-based-rank: factor} map',
         A('model'), A('tensor'), A('--factors', **REQ), A('--output', **REQ),
         A('--hypothesis', default='Singular-value scaling edit.'))
    _add(ssub, 'clamp', h_spectral_edit, 'Clamp singular values to [min_sv, max_sv] while preserving U and Vt',
         A('model'), A('tensor'), A('--min-sv', type=float), A('--max-sv', type=float), A('--output', **REQ),
         A('--hypothesis', default='Singular-value clamping edit.'))


def h_gabliterate(a):
    from . import gabliterate
    spec = _json(a.spec)
    return gabliterate.gabliterate(
        a.model,
        new_destination(a.output),
        spec['targets'],
        spec['directions'],
        axis=spec.get('axis', 'cols'),
        activations_by_tensor=spec.get('activations_by_tensor'),
        nullspace_threshold=spec.get('nullspace_threshold', 1e-4),
        nullspace_side=spec.get('nullspace_side', 'right'),
        hypothesis=spec.get('hypothesis', 'Multi-directional layer-weighted orthogonalization (Gabliteration).'),
    )


def h_graft_diff_to_lora(a):
    from . import graft
    return graft.diff_to_lora(
        a.baseline, a.tuned, new_destination(a.output),
        rank=a.rank, tensors=a.tensors or None, min_diff=a.min_diff, randomized=a.randomized,
    )


def h_graft_apply_lora(a):
    from . import graft
    return graft.apply_lora(a.model, a.lora, new_destination(a.output), alpha=a.alpha, hypothesis=a.hypothesis)


def h_graft_transplant(a):
    from . import graft
    return graft.transplant(a.recipient, a.donor, new_destination(a.output), a.tensors, alpha=a.alpha, hypothesis=a.hypothesis)


def h_graft_ties(a):
    from . import graft
    return graft.ties_merge(
        a.base, a.donors, new_destination(a.output),
        density=a.density, scale=a.scale, tensors=a.tensors or None, hypothesis=a.hypothesis,
    )


def h_graft_slerp(a):
    from . import graft
    return graft.slerp_merge(
        a.model_a, a.model_b, new_destination(a.output),
        t=a.t, dot_threshold=a.dot_threshold, tensors=a.tensors or None, hypothesis=a.hypothesis,
    )


def h_graft_dare(a):
    from . import graft
    return graft.dare_merge(
        a.base, a.donors, new_destination(a.output),
        drop_rate=a.drop_rate, scale=a.scale, seed=a.seed, ties=a.ties,
        tensors=a.tensors or None, hypothesis=a.hypothesis,
    )


def h_graft_della(a):
    from . import graft
    return graft.della_merge(
        a.base, a.donors, new_destination(a.output),
        density=a.density, epsilon=a.epsilon, scale=a.scale, seed=a.seed,
        tensors=a.tensors or None, hypothesis=a.hypothesis,
    )


def h_graft_rebasin(a):
    from . import graft
    return graft.align_permutations(
        a.reference, a.donor, new_destination(a.output),
        _json(a.pairs), hypothesis=a.hypothesis,
    )


def h_graft_steer(a):
    from . import graft
    acts_by_tensor = None
    tensors = a.tensors or None
    if a.activations:
        raw_acts = _json(a.activations)
        if isinstance(raw_acts, dict) and 'activations' in raw_acts:
            if not tensors or len(tensors) != 1:
                raise ValueError('extracted activations file requires specifying a single --tensors TENSOR, or pass a {tensor: matrix} JSON map')
            acts_by_tensor = {tensors[0]: raw_acts['activations']}
        elif isinstance(raw_acts, dict):
            acts_by_tensor = raw_acts
        else:
            if not tensors or len(tensors) != 1:
                raise ValueError('a raw 2D activations list requires specifying a single --tensors TENSOR, or pass a {tensor: matrix} JSON map')
            acts_by_tensor = {tensors[0]: raw_acts}
    return graft.contrastive_steer(
        a.base, a.pos, a.neg, new_destination(a.output),
        alpha=a.alpha, tensors=tensors,
        activations_by_tensor=acts_by_tensor,
        nullspace_threshold=a.nullspace_threshold,
        nullspace_side=a.nullspace_side,
        hypothesis=a.hypothesis,
    )


def h_graft_tsv(a):
    from . import graft
    return graft.tsv_merge(
        a.base, a.donors, new_destination(a.output),
        rank=a.rank, scale=a.scale, tensors=a.tensors or None, hypothesis=a.hypothesis,
    )


def graft_group(sub):
    gp = sub.add_parser('graft', help='Diff-to-LoRA, circuit transplanting, SLERP/TIES/DARE/DELLA/TSV merging, Git Re-Basin & contrastive steering')
    gsub = gp.add_subparsers(dest='graft_command', required=True)
    _add(gsub, 'diff-to-lora', h_graft_diff_to_lora, 'Extract DeltaW = W_tuned - W_base into a rank-r safetensors LoRA adapter',
         A('baseline'), A('tuned'), A('--output', **REQ), A('--rank', type=int, default=8),
         A('--min-diff', type=float, default=1e-9),
         A('--randomized', action='store_true', help='Use randomized SVD for large matrices'),
         A('--tensors', nargs='*'))
    _add(gsub, 'apply-lora', h_graft_apply_lora, 'Apply a nogd.lora.v1 adapter via a reversible patch',
         A('model'), A('--lora', **REQ), A('--output', **REQ), A('--alpha', type=float, default=1.0),
         A('--hypothesis', default='Apply extracted low-rank LoRA delta.'))
    _add(gsub, 'transplant', h_graft_transplant, 'Splice selected tensors from a donor checkpoint into a recipient (reversible)',
         A('recipient'), A('donor'), A('--tensors', nargs='+', **REQ), A('--output', **REQ),
         A('--alpha', type=float, default=1.0), A('--hypothesis', default='Transplant selected tensors from donor checkpoint.'))
    _add(gsub, 'ties-merge', h_graft_ties, 'TIES-Merge multiple donor checkpoints relative to a shared base (reversible)',
         A('base'), A('--donors', nargs='+', **REQ), A('--output', **REQ),
         A('--density', type=float, default=0.5), A('--scale', type=float, default=1.0),
         A('--tensors', nargs='*'), A('--hypothesis', default='TIES-Merging across donor checkpoints.'))
    _add(gsub, 'tsv-merge', h_graft_tsv, 'TSV-Merge: Task Singular Vector orthogonalized merging across donors (reversible)',
         A('base'), A('--donors', nargs='+', **REQ), A('--output', **REQ),
         A('--rank', type=int), A('--scale', type=float, default=1.0),
         A('--tensors', nargs='*'), A('--hypothesis', default='TSV-Merge orthogonalized multi-task merging.'))
    _add(gsub, 'slerp', h_graft_slerp, 'SLERP spherical linear interpolation between two checkpoints (reversible)',
         A('model_a'), A('model_b'), A('--output', **REQ), A('--t', type=float, default=0.5),
         A('--dot-threshold', type=float, default=0.9995),
         A('--tensors', nargs='*'), A('--hypothesis', default='SLERP interpolation between two checkpoints.'))
    _add(gsub, 'dare', h_graft_dare, 'DARE (Drop And REscale) merging across donor checkpoints (reversible)',
         A('base'), A('--donors', nargs='+', **REQ), A('--output', **REQ),
         A('--drop-rate', type=float, default=0.5), A('--scale', type=float, default=1.0),
         A('--seed', type=int, default=0), A('--ties', action='store_true'),
         A('--tensors', nargs='*'), A('--hypothesis', default='DARE task-vector merging.'))
    _add(gsub, 'della', h_graft_della, 'DELLA magnitude-weighted drop-and-rescale merging (reversible)',
         A('base'), A('--donors', nargs='+', **REQ), A('--output', **REQ),
         A('--density', type=float, default=0.5), A('--epsilon', type=float, default=0.2),
         A('--scale', type=float, default=1.0), A('--seed', type=int, default=0),
         A('--tensors', nargs='*'), A('--hypothesis', default='DELLA magnitude-weighted merging.'))
    _add(gsub, 'rebasin', h_graft_rebasin, 'Git Re-Basin exact Hungarian neuron permutation alignment (reversible)',
         A('reference'), A('donor'), A('--pairs', **REQ, help='JSON list of {out_tensor, in_tensor, bias_tensor?}'),
         A('--output', **REQ), A('--hypothesis', default='Git Re-Basin neuron permutation alignment.'))
    _add(gsub, 'steer', h_graft_steer, 'Contrastive weight steering: W_base + alpha * (W_pos - W_neg) with optional null-space guard (reversible)',
         A('base'), A('--pos', **REQ), A('--neg', **REQ), A('--output', **REQ),
         A('--alpha', type=float, default=1.0), A('--tensors', nargs='*'),
         A('--activations', help='Optional JSON map {tensor: K0_matrix} (or extracted activations for a single --tensors target)'),
         A('--nullspace-threshold', type=float, default=1e-4),
         A('--nullspace-side', choices=['right', 'left'], default='right'),
         A('--hypothesis', default='Contrastive weight steering.'))


def h_equiv_fold_norm(a):
    from . import equiv
    return equiv.fold_norm(
        a.model, new_destination(a.output), a.norm, a.linears,
        norm_bias=a.norm_bias, norm_offset=a.norm_offset,
        allow_bias_drift=a.allow_bias_drift, hypothesis=a.hypothesis,
    )


def h_equiv_smooth(a):
    from . import equiv
    return equiv.smooth_scale(
        a.model, new_destination(a.output), a.prev, a.next, _json(a.scales),
        prev_bias=a.prev_bias, allow_negative_scales=a.allow_negative_scales,
        hypothesis=a.hypothesis,
    )


def equiv_group(sub):
    ep = sub.add_parser('equiv', help='Exact function-preserving weight-space equivalence transforms (fold-norm, SmoothQuant)')
    esub = ep.add_subparsers(dest='equiv_command', required=True)
    _add(esub, 'fold-norm', h_equiv_fold_norm, 'Fold RMSNorm/LayerNorm gain (and optional bias) into downstream linear projections (reversible)',
         A('model'), A('--norm', **REQ), A('--linears', nargs='+', **REQ), A('--output', **REQ),
         A('--norm-bias', help='Optional explicit norm bias tensor (auto-detected from <norm>.bias when present)'),
         A('--norm-offset', type=float, default=0.0, help='Add constant offset to stored norm gain (use 1.0 for 1+gamma RMSNorm)'),
         A('--allow-bias-drift', action='store_true', help='Allow folding gain even if nonzero norm bias cannot be folded into linear biases'),
         A('--hypothesis', default='Exact RMSNorm/LayerNorm gain folding.'))
    _add(esub, 'smooth', h_equiv_smooth, 'SmoothQuant exact equivalence scaling across adjacent layers (reversible)',
         A('model'), A('--prev', **REQ), A('--next', nargs='+', **REQ), A('--scales', **REQ, help='JSON list of per-channel positive scales'),
         A('--prev-bias', help='Optional explicit prev bias tensor (auto-detected from <prev>.bias when present)'),
         A('--allow-negative-scales', action='store_true', help='Allow negative scales (only valid across purely linear pairs, never ReLU/SiLU)'),
         A('--output', **REQ), A('--hypothesis', default='SmoothQuant exact equivalence scaling.'))


def h_rome(a):
    from . import rome
    spec = _json(a.spec)
    res = rome.edit_facts(
        a.model,
        new_destination(a.output),
        spec['tensor'],
        spec['keys'],
        spec['target_values'],
        covariance=spec.get('covariance'),
        activations=spec.get('activations'),
        ridge=spec.get('ridge', 1e-4),
        nullspace_threshold=spec.get('nullspace_threshold', 1e-4),
        max_recall_error=spec.get('max_recall_error', a.max_recall_error),
        allow_infeasible=bool(spec.get('allow_infeasible', a.allow_infeasible)),
        hypothesis=spec.get('hypothesis', 'Closed-form ROME/MEMIT associative fact edit.'),
    )
    return res, 0 if res.get('ok', True) else 1


def h_pipeline_run(a):
    from . import pipeline
    return pipeline.run_pipeline(a.model, _json(a.spec), new_destination(a.output))


def pipeline_group(sub):
    _add(sub, 'gabliterate', h_gabliterate, 'Multi-directional, layer-weighted residual orthogonalization (with optional null-space guard)',
         A('model'), A('--spec', **REQ), A('--output', **REQ))
    _add(sub, 'rome', h_rome, 'Closed-form ROME/MEMIT (and AlphaEdit-MEMIT) associative fact editing (reversible)',
         A('model'), A('--spec', **REQ), A('--output', **REQ),
         A('--max-recall-error', type=float, help='Optional post-storage recall error tolerance (exits 1 if exceeded)'),
         A('--allow-infeasible', action='store_true', help='Exit 0 even when requested keys are blocked by protected activations'))
    pp = sub.add_parser('pipeline', help='Declarative multi-step Weight-Space Programming pipelines')
    psub = pp.add_subparsers(dest='pipeline_command', required=True)
    _add(psub, 'run', h_pipeline_run, 'Execute a declarative WSP pipeline JSON spec into one atomic reversible patch',
         A('model'), A('--spec', **REQ), A('--output', **REQ))


def h_quant_inspect(a):
    from . import quant_wsp
    return quant_wsp.inspect_quant(a.model, a.tensor, scale_tensor=a.scale_tensor, top_k=a.top_k)


def h_quant_edit(a):
    from . import quant_wsp
    return quant_wsp.quant_edit(
        a.model, new_destination(a.output), a.tensor, _json(a.spec),
        scale_tensor=a.scale_tensor, hypothesis=a.hypothesis,
    )


def quant_group(sub):
    qp = sub.add_parser('quant', help='Weight-Space Programming on quantized FP8_E4M3FN / I8 safetensors checkpoints')
    qsub = qp.add_subparsers(dest='quant_command', required=True)
    _add(qsub, 'inspect', h_quant_inspect, 'Dequantize and inspect column norms + SVD on an FP8/I8 tensor (zero forward passes)',
         A('model'), A('tensor'), A('--scale-tensor'), A('--top-k', type=int, default=8))
    _add(qsub, 'edit', h_quant_edit, 'Dequantize -> WSP edit -> re-quantize into a reversible nogd.quant-patch.v1 bundle',
         A('model'), A('tensor'), A('--spec', **REQ), A('--output', **REQ), A('--scale-tensor'),
         A('--hypothesis', default='Reversible WSP edit on quantized FP8/I8 tensor.'))


def parser():
    p = argparse.ArgumentParser(
        prog='nogd',
        description=__doc__.split('\n\n')[0],
        epilog=_CLI_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--version', '-V', action='version', version='NoGD ' + __version__)
    sub = p.add_subparsers(dest='command', required=True)
    for group in [
        core, edits, assoc_group, nullspace_group, toy, inference,
        analyze_group, prune_group, spectral_group, graft_group,
        equiv_group, quant_group, pipeline_group, tools,
    ]:
        group(sub)
    from . import cli_research, cli_blocks
    cli_research.declare(sub, _add, A, REQ)
    cli_blocks.declare(sub, _add, A, REQ)
    return p


def fail(error):
    detail = errors.describe(error)
    print('NoGD [' + detail['code'] + ']: ' + detail['message'], file=sys.stderr)
    print(json.dumps({'ok': False, 'error': detail}, allow_nan=False), file=sys.stderr)
    return errors.exit_code(error)


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        outcome = a.handler(a)
    except (
        errors.NoGDError,
        ValueError,
        KeyError,
        FileNotFoundError,
        FileExistsError,
        ImportError,
        TypeError,
        IndexError,
        OverflowError,
        PermissionError,
        IsADirectoryError,
    ) as error:
        return fail(error)
    result, code = outcome if isinstance(outcome, tuple) else (outcome, 0)
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
    return code


def entry():
    sys.exit(main() or 0)
