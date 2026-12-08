"""Hybrid Weight-Space Programming (WSP) MNIST Classifier (`nogd.solve` -> `nogd.circuit.v1`).

Combines:
  1. Stage 0 & 1: Interpretable Python perceptual geometry (noise-robust COM alignment,
     8-orientation sharpened HOG with concave compression & MAX+AVG pooling, 12-step
     cellular-automaton topological flood-fill hole detectors, 4-way ray-cast cavities).
  2. Stage 1B: Closed-form 2-layer ZCA-whitened k-means convolutional prototypes (`ZERO GD`):
     - `conv_p5`: 24 fine 5x5 2-polarity patch filters on 24x24 stride 2 -> 5x5 MAX pooled
     - `conv_macro`: 32 macro-shape 3x3x8 HOG filters on 6x6 -> 4x4 + 2x2 MAX pooled
  3. Stage 2A: Closed-form Block-PCA (`pca_spatial`, `pca_conv` -> 160 dims) + 600 Dual-Radius
     Mahalanobis Quartic Biweight RBF Prototypes (`mahal_prototypes`, `nogd.assoc`-compatible).
  4. Stage 2B: Modular inline solved perceptrons (all solved via exact closed-form Active-Set
     L2-SVM — ZERO gradient descent, ZERO backprop) + explicit Python `MUX`/`BRANCH` routing:
     - Semantic visual attributes (`attr_loop_family`, `attr_top_loop`, `attr_bot_loop`,
       `attr_narrow_1`, `attr_top_bar`, `attr_bot_bar`, `attr_open_left`, `attr_open_right`)
     - Explicit `BRANCH(is_loop_regime, loop_regime_expert, open_regime_expert)`
     - `global_expert` (10-class L2-SVM)
     - All 45 pairwise specialist perceptrons (`pair_i_vs_j`)
     - Structured tournament + bounded margin + global + routed scoring -> compiled `ARGMAX`!

All stages live inside ONE traceable Python program `mnist_hybrid_forward(obs)` that
compiles from all-zero tensors into ONE single `nogd.circuit.v1` CSR safetensors checkpoint.
"""
from __future__ import annotations

try:
    import numpy as _np
except ImportError:
    _np = None

from nogd.solve import (
    ARGMAX,
    BRANCH,
    CLAMP,
    H,
    I,
    MAX,
    MUL,
    OR,
    R,
    PrototypeHead,
    SolvedPerceptron,
    SolverBank,
    _ACTIVE_BANK,
    _kmeans_closed_form,
    dyadic_quantize,
    prototype_head,
    solve_l2_svm_perceptron,
    solved_perceptron,
)

if __package__:
    from .features import (
        L1_NAMES,
        extract_img24_com_np,
        extract_l1_from_img24_np,
        extract_l1_scalar,
        shift_img24_np,
    )
else:
    from features import (
        L1_NAMES,
        extract_img24_com_np,
        extract_l1_from_img24_np,
        extract_l1_scalar,
        shift_img24_np,
    )

NUM_P5_FILTERS = 24
NUM_MACRO_FILTERS = 32
PCA_SPATIAL_DIM = 80
PCA_CONV_DIM = 80
PCA_TOTAL_DIM = PCA_SPATIAL_DIM + PCA_CONV_DIM
PROTOS_PER_CLASS = 60
NUM_PROTOS = 10 * PROTOS_PER_CLASS

SEMANTIC_ATTRIBUTES = (
    ("attr_loop_family", (0, 6, 8, 9), (1, 2, 3, 5, 7)),
    ("attr_top_loop", (0, 8, 9), (1, 2, 3, 5, 7)),
    ("attr_bot_loop", (0, 6, 8), (1, 2, 3, 4, 7, 9)),
    ("attr_narrow_1", (1,), (0, 2, 3, 4, 5, 6, 7, 8, 9)),
    ("attr_top_bar", (5, 7), (0, 1, 4, 6, 8)),
    ("attr_bot_bar", (2,), (3, 4, 7, 9)),
    ("attr_open_left", (2, 3, 7), (0, 6, 8)),
    ("attr_open_right", (5, 6), (0, 3, 8, 9)),
)

DIGIT_PAIRS = tuple((i, j) for i in range(10) for j in range(i + 1, 10))


def build_stage2_feature_names():
    """Return canonical ordered tuple of all 3,272 named Stage-2B input features."""
    names = []
    names.extend(f"pca_sp_{k}" for k in range(PCA_SPATIAL_DIM))
    names.extend(f"pca_cv_{k}" for k in range(PCA_CONV_DIM))
    names.extend(f"rbf_tight_c{c}_p{p}" for c in range(10) for p in range(PROTOS_PER_CLASS))
    names.extend(f"rbf_wide_c{c}_p{p}" for c in range(10) for p in range(PROTOS_PER_CLASS))
    names.extend(L1_NAMES["hog8"])
    names.extend(L1_NAMES["topo"])
    names.extend(L1_NAMES["cavs"])
    names.extend(f"mac_max2_{r}_{c}_f{f}" for r in range(2) for c in range(2) for f in range(NUM_MACRO_FILTERS))
    names.extend(f"p5_maxpos_{r}_{c}_f{f}" for r in range(5) for c in range(5) for f in range(NUM_P5_FILTERS))
    names.extend(f"p5_maxneg_{r}_{c}_f{f}" for r in range(5) for c in range(5) for f in range(NUM_P5_FILTERS))
    return tuple(names)


STAGE2_FEATURE_NAMES = build_stage2_feature_names()
BA_FEATURE_NAMES = L1_NAMES["img12"] + L1_NAMES["hog6_avg"] + L1_NAMES["hog6_max"]
BB_FEATURE_NAMES = (
    tuple(f"p5_maxpos_{r}_{c}_f{f}" for r in range(5) for c in range(5) for f in range(NUM_P5_FILTERS))
    + tuple(f"p5_maxneg_{r}_{c}_f{f}" for r in range(5) for c in range(5) for f in range(NUM_P5_FILTERS))
    + tuple(f"mac_full_{r}_{c}_f{f}" for r in range(4) for c in range(4) for f in range(NUM_MACRO_FILTERS))
)


def _max4(a, b, c, d):
    return MAX(MAX(a, b), MAX(c, d))


# ---------------------------------------------------------------------------
# Unified Hybrid Python Forward Function (eager eval + symbolic trace -> CSR)
# ---------------------------------------------------------------------------
def extract_stage2_features_scalar(obs, bank=None):
    """Compute the full 3,272-dim Stage-2 feature vector using strictly traceable ops."""
    active_bank = bank if bank is not None else _ACTIVE_BANK.get()
    if active_bank is None:
        raise RuntimeError("extract_stage2_features_scalar requires an active SolverBank")

    l1 = extract_l1_scalar(obs)
    img24 = l1["img24"]
    hog6_grid = l1["hog6_grid"]

    # Stage 1B-1: Fine 5x5 2-polarity ZCA K-Means Patch Conv on 24x24 (stride 2 -> 10x10)
    conv_p5 = active_bank["conv_p5"]
    bp5_pos = conv_p5.diagnostics["bias_pos"]
    bp5_neg = conv_p5.diagnostics["bias_neg"]

    rp = [[[None] * NUM_P5_FILTERS for _ in range(10)] for _ in range(10)]
    rn = [[[None] * NUM_P5_FILTERS for _ in range(10)] for _ in range(10)]
    for gr in range(10):
        r0 = gr * 2
        for gc in range(10):
            c0 = gc * 2
            patch = [img24[r0 + dr][c0 + dc] / 256.0 for dr in range(5) for dc in range(5)]
            z_vec = solved_perceptron("conv_p5", patch, out_dim=NUM_P5_FILTERS, bank=active_bank)
            for f in range(NUM_P5_FILTERS):
                zf = z_vec[f]
                rp[gr][gc][f] = R(zf + bp5_pos[f])
                rn[gr][gc][f] = R(-zf + bp5_neg[f])

    p5_max_pos = []
    p5_max_neg = []
    for br in range(5):
        r0 = br * 2
        for bc in range(5):
            c0 = bc * 2
            for f in range(NUM_P5_FILTERS):
                p5_max_pos.append(I(_max4(rp[r0][c0][f], rp[r0][c0 + 1][f], rp[r0 + 1][c0][f], rp[r0 + 1][c0 + 1][f])))
                p5_max_neg.append(I(_max4(rn[r0][c0][f], rn[r0][c0 + 1][f], rn[r0 + 1][c0][f], rn[r0 + 1][c0 + 1][f])))

    # Stage 1B-2: Macro-Shape 3x3x8 ZCA K-Means Conv over hog6_grid (4x4 grid)
    mac_grid = [[[None] * NUM_MACRO_FILTERS for _ in range(4)] for _ in range(4)]
    mac_full = []
    for gr in range(4):
        for gc in range(4):
            # Canonical (o, dr, dc) patch order matching NumPy sliding_window_view
            mpatch = [hog6_grid[o][gr + dr][gc + dc] for o in range(8) for dr in range(3) for dc in range(3)]
            m_vec = solved_perceptron("conv_macro", mpatch, out_dim=NUM_MACRO_FILTERS, bank=active_bank)
            for f in range(NUM_MACRO_FILTERS):
                mac_grid[gr][gc][f] = m_vec[f]
                mac_full.append(m_vec[f])

    mac_max2 = []
    for br in range(2):
        r0 = br * 2
        for bc in range(2):
            c0 = bc * 2
            for f in range(NUM_MACRO_FILTERS):
                mac_max2.append(
                    I(_max4(mac_grid[r0][c0][f], mac_grid[r0][c0 + 1][f], mac_grid[r0 + 1][c0][f], mac_grid[r0 + 1][c0 + 1][f]))
                )

    # Stage 2A-1: Block-PCA soft-whitened projection -> Z_160
    ba_feats = l1["img12_flat"] + l1["hog6_avg_flat"] + l1["hog6_max_flat"]
    bb_feats = p5_max_pos + p5_max_neg + mac_full
    z_spatial = solved_perceptron("pca_spatial", ba_feats, out_dim=PCA_SPATIAL_DIM, bank=active_bank)
    z_conv = solved_perceptron("pca_conv", bb_feats, out_dim=PCA_CONV_DIM, bank=active_bank)
    z_160 = list(z_spatial) + list(z_conv)

    # Stage 2A-2: 600 Dual-Radius Mahalanobis Quartic Biweight RBF Prototypes (nogd.assoc-compatible!)
    proto_model = active_bank["mahal_prototypes"]
    r2_tight = proto_model.diagnostics["r2_tight"]
    r2_wide = proto_model.diagnostics["r2_wide"]
    neg_d2 = prototype_head("mahal_prototypes", z_160, num_prototypes=NUM_PROTOS, bank=active_bank)

    rbf_tight = []
    rbf_wide = []
    for k in range(NUM_PROTOS):
        nd = neg_d2[k]
        e1 = R((nd + r2_tight[k]) / 64.0)
        e2 = R((nd + r2_wide[k]) / 128.0)
        rbf_tight.append(MUL(e1, e1))
        rbf_wide.append(MUL(e2, e2))

    F = (
        z_160
        + rbf_tight
        + rbf_wide
        + l1["hog8_flat"]
        + l1["topo_flat"]
        + l1["cavs_flat"]
        + mac_max2
        + p5_max_pos
        + p5_max_neg
    )
    assert len(F) == len(STAGE2_FEATURE_NAMES), (len(F), len(STAGE2_FEATURE_NAMES))
    return F, l1


def mnist_hybrid_forward(obs):
    """Complete Hybrid WSP MNIST classifier compiled into one `nogd.circuit.v1` checkpoint."""
    F, l1 = extract_stage2_features_scalar(obs)

    # Semantic visual attribute routing predicate (combines cellular-automaton hole detector + learned attribute)
    attr_loop_score = solved_perceptron("attr_loop_family", F, out_dim=1)
    is_loop_regime = OR(l1["has_any_hole_hi"], H(attr_loop_score))

    # Explicit structural Python MUX/BRANCH between loop-regime and open-regime 10-class experts
    loop_scores = solved_perceptron("loop_regime_expert", F, out_dim=10)
    open_scores = solved_perceptron("open_regime_expert", F, out_dim=10)
    routed_scores = BRANCH(is_loop_regime, loop_scores, open_scores)

    # Global 10-class Active-Set L2-SVM expert
    global_scores = solved_perceptron("global_expert", F, out_dim=10)

    # All 45 One-vs-One Pairwise Specialist Perceptrons (e.g. pair_4_vs_9, pair_5_vs_3, ...)
    votes = [0.0] * 10
    margins = [0.0] * 10
    for i, j in DIGIT_PAIRS:
        sc = solved_perceptron(f"pair_{i}_vs_{j}", F, out_dim=1)
        win_i = H(sc)
        clamped = CLAMP(sc, -1.0, 1.0)
        votes[i] = votes[i] + win_i
        votes[j] = votes[j] + (1.0 - win_i)
        margins[i] = margins[i] + clamped
        margins[j] = margins[j] - clamped

    # Structured per-class hybrid combination (exact tournament + bounded margin + global + routed)
    final_scores = [
        votes[c] + 0.5 * margins[c] + global_scores[c] + 0.5 * routed_scores[c]
        for c in range(10)
    ]
    return ARGMAX(final_scores)


# ---------------------------------------------------------------------------
# Fast Vectorized NumPy Closed-Form Fitting (ZERO Gradient Descent!)
# ---------------------------------------------------------------------------
def _fit_zca_kmeans_filters_np(patches_flat, k_filters, *, zca_eps=0.1, q_bias=0.72, seed=7, active_norm=0.4):
    np = _np
    d = patches_flat.shape[1]
    c_mean = np.eye(d, dtype=np.float64) - np.full((d, d), 1.0 / d, dtype=np.float64)
    p_c = patches_flat @ c_mean.T
    norms = np.linalg.norm(p_c, axis=1)
    p_c = p_c[norms > active_norm]
    if len(p_c) > 20000:
        rng = np.random.default_rng(seed)
        p_c = p_c[rng.choice(len(p_c), size=20000, replace=False)]
    cov = (p_c.T @ p_c) / float(len(p_c))
    evals, evecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 0.0) + zca_eps)
    p_zca = (evecs * inv_sqrt[None, :]) @ evecs.T
    p_w = p_c @ p_zca.T
    p_wn = p_w / (np.linalg.norm(p_w, axis=1, keepdims=True) + 1e-8)
    centers = np.array(_kmeans_closed_form(p_wn, k_filters, iters=20, seed=seed, use_numpy=True))
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)
    w_eff = centers @ p_zca @ c_mean
    w_eff = w_eff / (np.linalg.norm(w_eff, axis=1, keepdims=True) + 1e-8)
    w_q = np.round(w_eff * 256.0) / 256.0
    resp_s = patches_flat[:25000] @ w_q.T
    b_pos = -np.round(np.quantile(resp_s, q_bias, axis=0) * 256.0) / 256.0
    b_neg = -np.round(np.quantile(-resp_s, q_bias, axis=0) * 256.0) / 256.0
    return w_q, b_pos, b_neg


def _fit_soft_pca_np(X, d_out, *, power=0.35):
    np = _np
    mu = X.mean(axis=0)
    xc = X - mu
    cov = (xc.T @ xc) / float(len(xc))
    evals, evecs = np.linalg.eigh(cov)
    top_ev = evals[-d_out:][::-1]
    top_v = evecs[:, -d_out:][:, ::-1]
    sc = 1.0 / np.power(np.maximum(top_ev, 0.0) + 0.05 * np.median(top_ev), power)
    w = np.round(((top_v * sc[None, :]).T) * 512.0) / 512.0
    b = -np.round((w @ mu) * 512.0) / 512.0
    return w, b


def extract_stage2_from_img24_np(img24, bank: SolverBank):
    """Vectorized NumPy mirror of `extract_stage2_features_scalar` (matches to ~1e-13)."""
    np = _np
    n = len(img24)
    l1 = extract_l1_from_img24_np(img24)

    # Stage 1B-1: 5x5 2-polarity ZCA patch conv
    conv_p5 = bank["conv_p5"]
    w_p5 = np.asarray(conv_p5.weights, dtype=np.float64)
    bp5_pos = np.asarray(conv_p5.diagnostics["bias_pos"], dtype=np.float64)
    bp5_neg = np.asarray(conv_p5.diagnostics["bias_neg"], dtype=np.float64)
    p5_win = np.lib.stride_tricks.sliding_window_view(img24 / 256.0, (5, 5), axis=(1, 2))[:, ::2, ::2]
    p5_flat = p5_win.reshape(n, 100, 25)
    z_p5 = p5_flat @ w_p5.T  # (n, 100, 24)
    rp = np.maximum(0.0, z_p5 + bp5_pos[None, None, :]).reshape(n, 10, 10, NUM_P5_FILTERS)
    rn = np.maximum(0.0, -z_p5 + bp5_neg[None, None, :]).reshape(n, 10, 10, NUM_P5_FILTERS)
    p5_max_pos = rp.reshape(n, 5, 2, 5, 2, NUM_P5_FILTERS).max(axis=(2, 4)).reshape(n, -1)
    p5_max_neg = rn.reshape(n, 5, 2, 5, 2, NUM_P5_FILTERS).max(axis=(2, 4)).reshape(n, -1)

    # Stage 1B-2: 3x3x8 macro-shape ZCA conv over hog6_grid (n, 8, 6, 6)
    conv_mac = bank["conv_macro"]
    w_mac = np.asarray(conv_mac.weights, dtype=np.float64)
    b_mac = np.asarray(conv_mac.bias, dtype=np.float64)
    h6_t = np.transpose(l1["hog6_grid"], (0, 2, 3, 1))  # (n, 6, 6, 8)
    # sliding_window_view along (1,2) produces (n, 4, 4, 8, 3, 3) -> canonical (o, dr, dc) order!
    mac_win = np.lib.stride_tricks.sliding_window_view(h6_t, (3, 3), axis=(1, 2)).reshape(n, 16, 72)
    mac_resp = np.maximum(0.0, mac_win @ w_mac.T + b_mac[None, None, :]).reshape(n, 4, 4, NUM_MACRO_FILTERS)
    mac_full = mac_resp.reshape(n, -1)
    mac_max2 = mac_resp.reshape(n, 2, 2, 2, 2, NUM_MACRO_FILTERS).max(axis=(2, 4)).reshape(n, -1)

    # Stage 2A-1: Block-PCA
    pca_sp = bank["pca_spatial"]
    pca_cv = bank["pca_conv"]
    ba = np.hstack([l1["img12_flat"], l1["hog6_avg_flat"], l1["hog6_max_flat"]])
    bb = np.hstack([p5_max_pos, p5_max_neg, mac_full])
    z_sp = ba @ np.asarray(pca_sp.weights, dtype=np.float64).T + np.asarray(pca_sp.bias, dtype=np.float64)[None, :]
    z_cv = bb @ np.asarray(pca_cv.weights, dtype=np.float64).T + np.asarray(pca_cv.bias, dtype=np.float64)[None, :]
    z_160 = np.hstack([z_sp, z_cv])

    # Stage 2A-2: Dual-Radius Mahalanobis Quartic Biweight RBF
    proto = bank["mahal_prototypes"]
    w_pr = np.asarray(proto.weights, dtype=np.float64)
    b_pr = np.asarray(proto.bias, dtype=np.float64)
    r2_t = np.asarray(proto.diagnostics["r2_tight"], dtype=np.float64)
    r2_w = np.asarray(proto.diagnostics["r2_wide"], dtype=np.float64)
    z_sq = np.sum(z_160 * z_160, axis=1, keepdims=True)
    neg_d2 = z_160 @ w_pr.T + b_pr[None, :] - z_sq
    e1 = np.maximum(0.0, (neg_d2 + r2_t[None, :]) / 64.0)
    e2 = np.maximum(0.0, (neg_d2 + r2_w[None, :]) / 128.0)
    rbf_tight = e1 * e1
    rbf_wide = e2 * e2

    F = np.hstack([
        z_160,
        rbf_tight,
        rbf_wide,
        l1["hog8_flat"],
        l1["topo_flat"],
        l1["cavs_flat"],
        mac_max2,
        p5_max_pos,
        p5_max_neg,
    ])
    return F, l1


def extract_stage2_batch_np(X_784, bank: SolverBank):
    return extract_stage2_from_img24_np(extract_img24_com_np(X_784), bank)


def fit_mnist_hybrid_bank(
    X_fit,
    y_fit,
    *,
    shift_augment=True,
    ridge_global=250.0,
    ridge_branch=150.0,
    ridge_attr=150.0,
    ridge_ovo=150.0,
    svm_iters=5,
    quantize_bits=10,
    verbose=True,
):
    """Solve EVERY stage of the MNIST Hybrid WSP program bottom-up in closed form (ZERO GD).

    Uses ONLY `(X_fit, y_fit)` — never touches `dev` or sealed `test`.
    """
    import time
    np = _np
    t0 = time.time()
    bank = SolverBank()

    # Step 1: Center fit images once and fit unsupervised ZCA K-Means Conv filters
    img_fit = extract_img24_com_np(X_fit)
    l1_clean = extract_l1_from_img24_np(img_fit)

    p5_patches = np.lib.stride_tricks.sliding_window_view(
        img_fit[:4000] / 256.0, (5, 5), axis=(1, 2)
    )[:, ::2, ::2].reshape(-1, 25)
    w_p5, bp5_pos, bp5_neg = _fit_zca_kmeans_filters_np(
        p5_patches, NUM_P5_FILTERS, zca_eps=0.05, q_bias=0.75, seed=5, active_norm=0.25
    )
    conv_p5 = SolvedPerceptron(
        "conv_p5",
        weights=w_p5.tolist(),
        bias=[0.0] * NUM_P5_FILTERS,
        feature_names=tuple(f"p5_{r}_{c}" for r in range(5) for c in range(5)),
        output_names=tuple(f"p5_f{f}" for f in range(NUM_P5_FILTERS)),
        activation="linear",
        quantize_bits=8,
        diagnostics={
            "solver": "zca_kmeans_patch_prototypes",
            "bias_pos": bp5_pos.tolist(),
            "bias_neg": bp5_neg.tolist(),
        },
    )
    bank.set(conv_p5)

    h6_t = np.transpose(l1_clean["hog6_grid"][:6000], (0, 2, 3, 1))
    mac_patches = np.lib.stride_tricks.sliding_window_view(h6_t, (3, 3), axis=(1, 2)).reshape(-1, 72)
    w_mac, bmac_pos, _ = _fit_zca_kmeans_filters_np(
        mac_patches, NUM_MACRO_FILTERS, zca_eps=0.10, q_bias=0.70, seed=13, active_norm=0.40
    )
    conv_mac = SolvedPerceptron(
        "conv_macro",
        weights=w_mac.tolist(),
        bias=bmac_pos.tolist(),
        feature_names=tuple(f"mh6_o{o}_{r}_{c}" for o in range(8) for r in range(3) for c in range(3)),
        output_names=tuple(f"mac_f{f}" for f in range(NUM_MACRO_FILTERS)),
        activation="relu",
        quantize_bits=8,
        diagnostics={"solver": "zca_kmeans_macro_prototypes"},
    )
    bank.set(conv_mac)
    if verbose:
        print(f"[fit] Stage 1B ZCA K-Means Conv filters solved in {time.time() - t0:.2f}s")

    # Step 2: Fit Block-PCA (spatial + conv) in closed form
    t1 = time.time()
    n = len(img_fit)
    p5_win = np.lib.stride_tricks.sliding_window_view(img_fit / 256.0, (5, 5), axis=(1, 2))[:, ::2, ::2].reshape(n, 100, 25)
    z_p5 = p5_win @ w_p5.T
    rp = np.maximum(0.0, z_p5 + bp5_pos[None, None, :]).reshape(n, 10, 10, NUM_P5_FILTERS)
    rn = np.maximum(0.0, -z_p5 + bp5_neg[None, None, :]).reshape(n, 10, 10, NUM_P5_FILTERS)
    p5_max_pos = rp.reshape(n, 5, 2, 5, 2, NUM_P5_FILTERS).max(axis=(2, 4)).reshape(n, -1)
    p5_max_neg = rn.reshape(n, 5, 2, 5, 2, NUM_P5_FILTERS).max(axis=(2, 4)).reshape(n, -1)

    h6_all = np.transpose(l1_clean["hog6_grid"], (0, 2, 3, 1))
    mac_win = np.lib.stride_tricks.sliding_window_view(h6_all, (3, 3), axis=(1, 2)).reshape(n, 16, 72)
    mac_full = np.maximum(0.0, mac_win @ w_mac.T + bmac_pos[None, None, :]).reshape(n, -1)

    ba_c = np.hstack([l1_clean["img12_flat"], l1_clean["hog6_avg_flat"], l1_clean["hog6_max_flat"]])
    bb_c = np.hstack([p5_max_pos, p5_max_neg, mac_full])
    wa, b_a = _fit_soft_pca_np(ba_c, PCA_SPATIAL_DIM, power=0.35)
    wb, b_b = _fit_soft_pca_np(bb_c, PCA_CONV_DIM, power=0.35)

    bank.set(SolvedPerceptron(
        "pca_spatial", wa.tolist(), b_a.tolist(),
        feature_names=BA_FEATURE_NAMES,
        output_names=tuple(f"pca_sp_{k}" for k in range(PCA_SPATIAL_DIM)),
        activation="linear", quantize_bits=9,
        diagnostics={"solver": "closed_form_soft_whitened_pca"},
    ))
    bank.set(SolvedPerceptron(
        "pca_conv", wb.tolist(), b_b.tolist(),
        feature_names=BB_FEATURE_NAMES,
        output_names=tuple(f"pca_cv_{k}" for k in range(PCA_CONV_DIM)),
        activation="linear", quantize_bits=9,
        diagnostics={"solver": "closed_form_soft_whitened_pca"},
    ))

    # Step 3: Fit 600 Closed-Form Per-Class Mahalanobis Style Prototypes (`PrototypeHead`)
    z_c = np.hstack([ba_c @ wa.T + b_a[None, :], bb_c @ wb.T + b_b[None, :]])
    centers = []
    class_ids = []
    proto_labels = []
    for c in range(10):
        cs = _kmeans_closed_form(z_c[y_fit == c], PROTOS_PER_CLASS, iters=18, seed=200 + c * 19, use_numpy=True)
        for p_idx, vec in enumerate(cs):
            centers.append([dyadic_quantize(v, 6) for v in vec])
            class_ids.append(c)
            proto_labels.append(f"mahal_c{c}_p{p_idx}")
    c_arr = np.asarray(centers, dtype=np.float64)
    s_sub = z_c[:8000]
    d2_s = np.sum(s_sub * s_sub, axis=1, keepdims=True) + np.sum(c_arr * c_arr, axis=1)[None, :] - 2.0 * (s_sub @ c_arr.T)
    r2_tight = (np.round(np.quantile(d2_s, 0.25, axis=0) * 16.0) / 16.0).tolist()
    r2_wide = (np.round(np.quantile(d2_s, 0.75, axis=0) * 16.0) / 16.0).tolist()

    proto_head = PrototypeHead(
        "mahal_prototypes",
        centers=centers,
        class_ids=class_ids,
        labels=proto_labels,
        feature_names=tuple(f"pca_sp_{k}" for k in range(PCA_SPATIAL_DIM)) + tuple(f"pca_cv_{k}" for k in range(PCA_CONV_DIM)),
        metric="exact_neg_l2",
        activation="linear",
        scale=1.0,
        quantize_bits=12,
        diagnostics={
            "solver": "closed_form_kmeans_mahalanobis_biweight",
            "per_class": PROTOS_PER_CLASS,
            "r2_tight": r2_tight,
            "r2_wide": r2_wide,
        },
    )
    bank.set(proto_head)
    if verbose:
        print(f"[fit] Stage 2A Block-PCA + 600 Mahalanobis Prototypes solved in {time.time() - t1:.2f}s")

    # Step 4: Build Stage-2 training matrix (clean fit + optional 4x 1-px micro-shift augmentation on fit ONLY)
    t2 = time.time()
    f0, l1_0 = extract_stage2_from_img24_np(img_fit, bank)
    f_parts = [f0]
    y_parts = [y_fit]
    hole_parts = [l1_0["has_any_hole_hi"]]
    if shift_augment:
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            fa, l1_a = extract_stage2_from_img24_np(shift_img24_np(img_fit, dy, dx), bank)
            f_parts.append(fa)
            y_parts.append(y_fit)
            hole_parts.append(l1_a["has_any_hole_hi"])
    F_tr = np.vstack(f_parts)
    y_tr = np.concatenate(y_parts)
    hole_tr = np.concatenate(hole_parts)
    if verbose:
        print(f"[fit] Stage-2 training matrix built: {F_tr.shape} in {time.time() - t2:.2f}s")

    # Step 5: Solve Semantic Visual Attribute Perceptrons (Active-Set L2-SVM, ZERO GD!)
    # `attr_loop_family` drives the compiled MUX routing gate so we fit it on full F_tr;
    # the other 7 diagnostic semantic attributes fit on clean 50k `f0` for fast reporting.
    t3 = time.time()
    attr_loop_pred_tr = None
    for anm, pos_cls, neg_cls in SEMANTIC_ATTRIBUTES:
        use_full = anm == "attr_loop_family"
        x_src, y_src = (F_tr, y_tr) if use_full else (f0, y_fit)
        r_val = ridge_attr if use_full else max(25.0, ridge_attr / 5.0)
        mask = np.isin(y_src, pos_cls + neg_cls)
        ya = np.where(np.isin(y_src[mask], pos_cls), 1.0, -1.0)
        perc = solve_l2_svm_perceptron(
            anm,
            x_src[mask],
            ya,
            feature_names=STAGE2_FEATURE_NAMES,
            output_names=(anm,),
            ridge=r_val,
            max_iters=svm_iters,
            quantize_bits=quantize_bits,
            use_numpy=True,
        )
        bank.set(perc)
        if anm == "attr_loop_family":
            attr_loop_pred_tr = np.asarray(perc.predict_batch(F_tr, use_numpy=True), dtype=np.float64)
    if verbose:
        print(f"[fit] 8 Semantic Visual Attribute perceptrons solved in {time.time() - t3:.2f}s")

    # Step 6: Solve Explicit Structural MUX Branch Experts (loop_regime_expert & open_regime_expert)
    t4 = time.time()
    Y_oh = np.full((len(y_tr), 10), -1.0, dtype=np.float64)
    Y_oh[np.arange(len(y_tr)), y_tr] = 1.0

    is_loop_tr = (hole_tr > 0.5) | (attr_loop_pred_tr > 0.0)
    bank.set(solve_l2_svm_perceptron(
        "loop_regime_expert",
        F_tr[is_loop_tr],
        Y_oh[is_loop_tr],
        feature_names=STAGE2_FEATURE_NAMES,
        output_names=tuple(f"loop_logit_{c}" for c in range(10)),
        ridge=ridge_branch,
        max_iters=svm_iters,
        quantize_bits=quantize_bits,
        use_numpy=True,
    ))
    bank.set(solve_l2_svm_perceptron(
        "open_regime_expert",
        F_tr[~is_loop_tr],
        Y_oh[~is_loop_tr],
        feature_names=STAGE2_FEATURE_NAMES,
        output_names=tuple(f"open_logit_{c}" for c in range(10)),
        ridge=ridge_branch,
        max_iters=svm_iters,
        quantize_bits=quantize_bits,
        use_numpy=True,
    ))
    if verbose:
        print(
            f"[fit] MUX Branch Experts (loop={int(is_loop_tr.sum())}, open={int((~is_loop_tr).sum())}) "
            f"solved in {time.time() - t4:.2f}s"
        )

    # Step 7: Solve Global 10-Class Expert (Active-Set L2-SVM)
    t5 = time.time()
    bank.set(solve_l2_svm_perceptron(
        "global_expert",
        F_tr,
        Y_oh,
        feature_names=STAGE2_FEATURE_NAMES,
        output_names=tuple(f"global_logit_{c}" for c in range(10)),
        ridge=ridge_global,
        max_iters=svm_iters,
        quantize_bits=quantize_bits,
        use_numpy=True,
    ))
    if verbose:
        print(f"[fit] Global 10-class L2-SVM expert solved in {time.time() - t5:.2f}s")

    # Step 8: Solve All 45 One-vs-One Pairwise Specialist Perceptrons
    t6 = time.time()
    for i, j in DIGIT_PAIRS:
        mask = (y_tr == i) | (y_tr == j)
        yp = np.where(y_tr[mask] == i, 1.0, -1.0)
        bank.set(solve_l2_svm_perceptron(
            f"pair_{i}_vs_{j}",
            F_tr[mask],
            yp,
            feature_names=STAGE2_FEATURE_NAMES,
            output_names=(f"pair_{i}_vs_{j}",),
            ridge=ridge_ovo,
            max_iters=svm_iters,
            quantize_bits=quantize_bits,
            use_numpy=True,
        ))
    if verbose:
        print(f"[fit] 45 Pairwise Specialist L2-SVM perceptrons solved in {time.time() - t6:.2f}s")
        print(f"[fit] TOTAL closed-form solve time (ZERO GD): {time.time() - t0:.2f}s")
    return bank


def predict_hybrid_batch_np(X_784, bank: SolverBank):
    """Fast vectorized evaluation of `mnist_hybrid_forward` for dev diagnostics."""
    np = _np
    F, l1 = extract_stage2_batch_np(X_784, bank)
    attr_loop = np.asarray(bank["attr_loop_family"].predict_batch(F, use_numpy=True), dtype=np.float64)
    is_loop = (l1["has_any_hole_hi"] > 0.5) | (attr_loop > 0.0)

    loop_sc = np.asarray(bank["loop_regime_expert"].predict_batch(F, use_numpy=True), dtype=np.float64)
    open_sc = np.asarray(bank["open_regime_expert"].predict_batch(F, use_numpy=True), dtype=np.float64)
    routed_sc = np.where(is_loop[:, None], loop_sc, open_sc)
    glob_sc = np.asarray(bank["global_expert"].predict_batch(F, use_numpy=True), dtype=np.float64)

    n = len(F)
    votes = np.zeros((n, 10), dtype=np.float64)
    margins = np.zeros((n, 10), dtype=np.float64)
    pair_scores = {}
    for i, j in DIGIT_PAIRS:
        sc = np.asarray(bank[f"pair_{i}_vs_{j}"].predict_batch(F, use_numpy=True), dtype=np.float64)
        pair_scores[(i, j)] = sc
        wi = (sc > 0.0).astype(np.float64)
        votes[:, i] += wi
        votes[:, j] += (1.0 - wi)
        cl = np.clip(sc, -1.0, 1.0)
        margins[:, i] += cl
        margins[:, j] -= cl

    final_scores = votes + 0.5 * margins + glob_sc + 0.5 * routed_sc
    preds = np.argmax(final_scores, axis=1)
    return {
        "preds": preds,
        "final_scores": final_scores,
        "global_scores": glob_sc,
        "routed_scores": routed_sc,
        "votes": votes,
        "margins": margins,
        "is_loop": is_loop,
        "F": F,
        "l1": l1,
        "pair_scores": pair_scores,
    }
