"""Independent CPU checks for a native FP8 projection."""

def project(inputs, weight, input_scale, weight_scale, quantize=True):
    import torch
    if quantize:
        values = (inputs/input_scale).clamp(-448,448).to(torch.float8_e4m3fn).float()
        values = (values @ weight.T) * (input_scale*weight_scale)
    else:
        values = (inputs @ weight.T) * weight_scale
    return values.bfloat16().float()


def metrics(predicted, actual):
    import numpy as np
    a, b = np.asarray(predicted, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid reconstruction comparison')
    return {'relative_l2': float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
            'max_abs': float(np.max(np.abs(a - b))),
            'equal_fraction': float(np.mean(a == b))}
