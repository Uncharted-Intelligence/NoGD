"""NoGD (!GD) — Weight-space programming harness for safetensors checkpoints."""

__version__ = "0.3.0"

import importlib

# Lazy top-level exports keep `import nogd` instant and zero-dependency while
# letting callers access core classes, functions, and submodules directly.
_SUBMODULES = {
    "analyze",
    "assoc",
    "atlas",
    "audit",
    "blocks",
    "budget",
    "bundle",
    "checkpoint",
    "circuit",
    "circuit_viz",
    "compatibility",
    "demo",
    "doctor",
    "equiv",
    "errors",
    "es",
    "fp8_projection",
    "gabliterate",
    "graft",
    "graph",
    "graph_expansion",
    "itemstats",
    "nullspace",
    "nvfp4",
    "pipeline",
    "prune",
    "quant_wsp",
    "research",
    "rome",
    "runtime",
    "schema_docs",
    "schemas",
    "search",
    "skill",
    "solve",
    "spectral",
    "teach",
}

_EXPORTS = {
    # Errors
    "NoGDError": ("errors", "NoGDError"),
    "DependencyMissing": ("errors", "DependencyMissing"),
    # Checkpoint & graph
    "inventory": ("checkpoint", "inventory"),
    "fingerprint": ("checkpoint", "fingerprint"),
    "read_slice": ("checkpoint", "read_slice"),
    "tensor_bytes": ("checkpoint", "tensor_bytes"),
    "unpack": ("checkpoint", "unpack"),
    "pack": ("checkpoint", "pack"),
    "build_patch": ("checkpoint", "build_patch"),
    "export_patch": ("checkpoint", "export_patch"),
    "inspect_model": ("graph", "inspect_model"),
    "add_note": ("graph", "add_note"),
    "render_graph": ("graph", "render"),
    "attach_run": ("graph", "attach_run"),
    "expand_graph": ("graph_expansion", "expand"),
    # Weight-only analysis (READ)
    "norms": ("analyze", "norms"),
    "svd": ("analyze", "svd"),
    "unembed": ("analyze", "unembed"),
    "diff": ("analyze", "diff"),
    "audit_spectral": ("analyze", "audit_spectral"),
    "overlap": ("analyze", "overlap"),
    # Editing, merging, pruning, equivalence & quantized WSP (FIX / COMPRESS)
    "edit_facts": ("rome", "edit_facts"),
    "compute_memit_delta": ("rome", "compute_memit_delta"),
    "gabliterate_weights": ("gabliterate", "gabliterate"),
    "orthonormal_basis": ("gabliterate", "orthonormal_basis"),
    "compute_nullspace_projector": ("nullspace", "compute_nullspace_projector"),
    "project_delta": ("nullspace", "project_delta"),
    "preservation_drift": ("nullspace", "preservation_drift"),
    "build_nullspace_patch": ("nullspace", "build_nullspace_patch"),
    "spectral_edit": ("spectral", "spectral_edit"),
    "full_svd": ("spectral", "full_svd"),
    "randomized_svd": ("spectral", "randomized_svd"),
    "diff_to_lora": ("graft", "diff_to_lora"),
    "apply_lora": ("graft", "apply_lora"),
    "transplant": ("graft", "transplant"),
    "ties_merge": ("graft", "ties_merge"),
    "tsv_merge": ("graft", "tsv_merge"),
    "slerp_merge": ("graft", "slerp_merge"),
    "dare_merge": ("graft", "dare_merge"),
    "della_merge": ("graft", "della_merge"),
    "align_permutations": ("graft", "align_permutations"),
    "contrastive_steer": ("graft", "contrastive_steer"),
    "prune_channels": ("prune", "prune_channels"),
    "prune_from_atlas": ("prune", "prune_from_atlas"),
    "compact_checkpoint": ("prune", "compact_checkpoint"),
    "prune_nm": ("prune", "prune_nm"),
    "fold_norm": ("equiv", "fold_norm"),
    "smooth_scale": ("equiv", "smooth_scale"),
    "inspect_quant": ("quant_wsp", "inspect_quant"),
    "quant_edit": ("quant_wsp", "quant_edit"),
    "export_quant_patch": ("quant_wsp", "export_quant_patch"),
    "evolve_tensor": ("es", "evolve_tensor"),
    "evolve_circuit": ("es", "evolve_circuit"),
    "run_pipeline": ("pipeline", "run_pipeline"),
    # From-zero compilation: circuits, named perceptrons & associative memory (WRITE)
    "Graph": ("circuit", "Graph"),
    "CompiledNetwork": ("circuit", "CompiledNetwork"),
    "compile_checkpoint": ("circuit", "compile_checkpoint"),
    "EPS": ("circuit", "EPS"),
    "SolvedPerceptron": ("solve", "SolvedPerceptron"),
    "PrototypeHead": ("solve", "PrototypeHead"),
    "SolverBank": ("solve", "SolverBank"),
    "PurityError": ("solve", "PurityError"),
    "solve_perceptron": ("solve", "solve_perceptron"),
    "solve_l2_svm_perceptron": ("solve", "solve_l2_svm_perceptron"),
    "solve_prototypes": ("solve", "solve_prototypes"),
    "solved_perceptron": ("solve", "solved_perceptron"),
    "prototype_head": ("solve", "prototype_head"),
    "solver_context": ("solve", "solver_context"),
    "fit_hybrid": ("solve", "fit_hybrid"),
    "trace_hybrid": ("solve", "trace_hybrid"),
    "compile_hybrid": ("solve", "compile_hybrid"),
    "audit_hybrid": ("solve", "audit_hybrid"),
    "AssociativeMemory": ("assoc", "AssociativeMemory"),
    "CompiledAssociativeMemory": ("assoc", "CompiledAssociativeMemory"),
    "patch_row": ("assoc", "patch_row"),
    "render_circuit_html": ("circuit_viz", "render_html"),
    # Audits & governance (META)
    "check_zero_ablation": ("audit", "check_zero_ablation"),
    "check_rollback": ("audit", "check_rollback"),
    "check_lockstep": ("audit", "check_lockstep"),
    "check_boundaries": ("audit", "check_boundaries"),
    "check_locality": ("audit", "check_locality"),
    "check_halting": ("audit", "check_halting"),
    "check_efficiency": ("audit", "check_efficiency"),
    "verify_circuit": ("audit", "verify_circuit"),
    "init_budget": ("budget", "init_budget"),
    "budget_status": ("budget", "status"),
    "consume_eval": ("budget", "consume_eval"),
    "verify_budget": ("budget", "verify_budget"),
    "resolve_device": ("runtime", "resolve_device"),
}


def apply_patch(model, patch, output):
    """Apply a verified NoGD patch bundle to `model` and write a new checkpoint at `output`."""
    from .checkpoint import export_patch
    return export_patch(model, patch, output, reverse=False)


def revert_patch(model, patch, output):
    """Reverse a verified NoGD patch bundle on `model` and restore the original bytes at `output`."""
    from .checkpoint import export_patch
    return export_patch(model, patch, output, reverse=True)


def __getattr__(name):
    if name in _SUBMODULES:
        mod = importlib.import_module("." + name, __name__)
        globals()[name] = mod
        return mod
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module("." + mod_name, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS) | set(_SUBMODULES))


__all__ = sorted(
    ["__version__", "apply_patch", "revert_patch"]
    + list(_EXPORTS.keys())
    + list(_SUBMODULES)
)
