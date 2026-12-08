"""Reserve zero MLP channels before fitting and retain every native slice throughout."""
import json
from pathlib import Path
import torch
from . import teach_width


def reserve(model, answer_tokens):
    """Reserve enough pairs for every token before capturing construction states."""
    width = model.config.intermediate_size; extra = 64*max(1, (max(4, 2*answer_tokens)+63)//64)
    if hasattr(model, '_teach_original_width'):
        raise ValueError('Working model was already expanded')
    for layer in model.model.layers:
        teach_width.extend_layer(layer, extra)
    model.config.intermediate_size = width+extra; model._teach_original_width = width
    return dict(original_width=width, target_width=width+extra, channels_added_per_layer=extra)


def slots(model, block, count):
    width = model._teach_original_width
    if count < 0 or width+count > model.config.intermediate_size:
        raise ValueError('Appended writer reservation exceeded')
    indices = list(range(width, width+count)); mlp = model.model.layers[block].mlp; old = []
    for kind in ('gate_proj', 'up_proj', 'down_proj'):
        value = getattr(mlp, kind).weight.detach()
        selected = value[:,indices] if kind == 'down_proj' else value[indices]
        if bool(torch.count_nonzero(selected)):
            raise ValueError('Appended writer reservation is already occupied')
        old.append(selected.cpu().double())
    return indices, tuple(old)


def marker(model, material, block, count, algebra):
    indices, old = slots(model, block, count)
    return indices, dict(label='appended zero channels', neurons=indices, changed_down_weights=0,
                         design_reply_changes=0, design_reply_changed_chats=0,
                         justification='Allocation does not alter any weights; native channels are retained throughout fitting.')


def answers(model, material, steps, x, h, said, first, count):
    indices, old = slots(model, len(model.model.layers)-1, count); at = said >= 0
    record = dict(neurons=indices, method='appended zero channels', changed_down_weights=0,
                  justification='No native reconstruction or correction; captured states remain unchanged by allocation.')
    return steps, x[at], h[at], said[at], old, indices, record


def finish(model, source, report):
    width = model._teach_original_width; original = json.loads((Path(source)/'config.json').read_text())
    if original['intermediate_size'] != width:
        raise ValueError('Reserved model differs from source width')
    stages = [v for v in report['decision'].values() if isinstance(v, dict) and 'block' in v]
    stages += [dict(block=report['step_block'], neurons=report['step_neurons'])]
    if any(any(i < width or i >= model.config.intermediate_size for i in stage['neurons']) for stage in stages):
        raise ValueError('Writer allocation escaped appended channels')
    extra = model.config.intermediate_size-width
    report['width_expansion'] = dict(original_width=width, target_width=width+extra, channels_added_per_layer=extra,
        parameters_added=3*original['hidden_size']*extra*original['num_hidden_layers'],
        placements=[dict(block=s['block'], appended_neurons=list(s['neurons'])) for s in stages],
        native_retention='Original native slices retained throughout; export verifies every stored prefix',
        fitting='Zero channels appended before state capture; no native donor removal, reconstruction or repair')
    return report['width_expansion']
