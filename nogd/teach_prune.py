"""Free MLP channels while reconstructing their native computation by linear algebra."""
import torch
import torch.nn.functional as F


def covariance(groups, gate, up, device):
    """Equal group weights; evenly sample at most 32768 states per population."""
    g, u = [w.to(device, torch.float32) for w in (gate, up)]
    total = torch.zeros(len(g), len(g), dtype=torch.double); counts = []
    with torch.inference_mode():
        for group in groups:
            chosen = torch.linspace(0, len(group)-1, min(32768, len(group))).long(); states = group[chosen]
            moment = torch.zeros(len(g), len(g), device=device, dtype=torch.float32)
            for part in states.split(1024):
                x = part.to(device, torch.float32); active = F.silu(x@g.T)*(x@u.T)
                moment.add_(active.T@active/len(states))
            total += moment.cpu().double(); counts.append(len(states))
    return total/len(groups), counts


def eliminate(down, moment, count, ridge=1e-3):
    """Successively impose zero columns with the least quadratic output error; no gradients."""
    if not 0 <= count < down.shape[1] or not bool(torch.isfinite(moment).all()):
        raise ValueError('Invalid neuron count or nonfinite covariance')
    norms = moment.diagonal().sqrt().clamp_min(1e-20); normal = moment/norms[:,None]/norms[None]
    normal.diagonal().add_(ridge); inverse = torch.linalg.inv(normal)
    weights = down.double()*norms; removed = []
    for _ in range(count):
        cost = weights.square().sum(0)/inverse.diagonal().clamp_min(1e-20); cost[removed] = float('inf')
        index = int(cost.argmin()); pivot = inverse[index].clone()
        weights -= torch.outer(weights[:,index].clone()/pivot[index], pivot)
        inverse -= torch.outer(pivot,pivot)/pivot[index]
        weights[:,index] = 0; inverse[index] = 0; inverse[:,index] = 0; removed.append(index)
    return removed, (weights/norms).to(torch.bfloat16).double()


def prepare(groups, old, count, device):
    """Select channels and compensate their removal, including the stored BF16 rounding."""
    gate, up, down = old; moment, counts = covariance(groups, gate, up, device)
    neurons, changed = eliminate(down, moment, count); delta = changed-down
    error = float(((delta@moment)*delta).sum().clamp_min(0)/down.shape[0])**.5
    record = dict(neurons=neurons, samples=counts, ridge=.001, stored_residual_rms=error,
                  changed_down_weights=int((changed!=down).sum()))
    return neurons, changed, record


def delta_residual(x, gate, up, delta, device):
    """Exact native MLP output difference for fixed inputs, using inference FP32 arithmetic."""
    g, u, d = [w.to(device, torch.float32) for w in (gate, up, delta)]; out = []
    with torch.inference_mode():
        for part in x.split(1024):
            values = part.to(device, torch.float32); active = F.silu(values@g.T)*(values@u.T)
            out.append((active@d.T).cpu())
    return torch.cat(out)


def adjusted_steps(steps, gate, up, delta, device):
    """Keep calibration consistent with compensated native channels."""
    counts = [len(x) for x,h in steps]
    shifts = delta_residual(torch.cat([x for x,h in steps]), gate, up, delta, device).split(counts)
    return [(x,h+move) for (x,h),move in zip(steps,shifts)]
