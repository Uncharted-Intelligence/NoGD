"""Retry the broader source fit when the answer guard contracts to one step."""
import time

import torch

TIME_LIMIT = 900
FINISH_ALLOWANCE = 120


def appended_weights(model):
    """Views of the reserved channels, leaving all original weights untouched."""
    width = model._teach_original_width
    for layer in model.model.layers:
        mlp = layer.mlp
        yield mlp.gate_proj.weight[width:]
        yield mlp.up_proj.weight[width:]
        yield mlp.down_proj.weight[:, width:]


def guard_depth(report):
    if report.get('candidate_status') != 'constructed':
        return 0
    guard = report.get('source_absent_guard', {}).get('chosen') or {}
    return guard.get('steps', 0)


def timed_to_retry(started, primary_seconds, now):
    return now-started + 1.2*primary_seconds + FINISH_ALLOWANCE < TIME_LIMIT


def retry(model, material, base, primary, algebra):
    views = list(appended_weights(model))
    saved = [view.detach().clone() for view in views]
    alternate = {}
    keep = False
    try:
        with torch.no_grad():
            for view in views:
                view.zero_()
        last = algebra.fit_program(model, dict(material, user_source_banks=None), alternate, base)
        keep = guard_depth(alternate) > guard_depth(primary)
    except (ValueError, torch.linalg.LinAlgError) as error:
        alternate['failure'] = str(error)
    finally:
        if not keep:
            with torch.no_grad():
                if len(views) != len(saved):
                    raise ValueError('views and saved tensor counts differ')
                for view, value in zip(views, saved):
                    view.copy_(value)
    return (last if keep else None), alternate


def report_selected(report, trial):
    timings = report.get('phase_seconds', {}) | trial.get('phase_seconds', {})
    report.update(trial)
    report['phase_seconds'] = timings


def resolve_retry(model, material, report, base, started, algebra, primary, last, seconds):
    note = dict(selected='example_context', primary_guard_steps=guard_depth(primary), primary_seconds=seconds)
    selected = primary
    if timed_to_retry(started, seconds, time.monotonic()):
        alternate_last, alternate = retry(model, material, base, primary, algebra)
        note.update(full_guard_steps=guard_depth(alternate), full_phases=alternate.get('phase_seconds', {}),
                    full_failure=alternate.get('failure'))
        if alternate_last is not None:
            note['selected'] = 'full_context'
            last, selected = alternate_last, alternate
    else:
        note['retry_skipped'] = 'Remaining time reserved for checkpoint check and export'
    report_selected(report, selected)
    report['source_scope_selection'] = note
    return last


def fit(model, material, report, base, started, algebra):
    primary = {}
    before = time.monotonic()
    try:
        last = algebra.fit_program(model, dict(material), primary, base)
    except Exception:
        report_selected(report, primary)
        raise
    depth = guard_depth(primary)
    if material.get('user_source_banks') is None or depth >= min(4,len(material['answer'])):
        report_selected(report, primary)
        return last
    return resolve_retry(model, material, report, base, started, algebra, primary, last, time.monotonic()-before)
