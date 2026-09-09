#!/usr/bin/env python3

# python anova_human.py \
#   --band alpha \
#   --drowsy 3 6 7 8 10 14 26 \
#   --responsive 2 5 9 13 18 20 22 23 24 25 27 28 29 \
#   --csv-out graph_metrics_alpha.csv

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2

STATES = ["baseline","mild","moderate","recovery"]


# Electrode order expected by the 19-channel EEG adjacency matrix.
ELECTRODES_19 = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Pz", "Cz",
]

# Conservative frontal/posterior partition used for S_FP.
FRONTAL_ELECTRODES = {"Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"}
POSTERIOR_ELECTRODES = {"P3", "P4", "O1", "O2", "Pz"}

from utils import convert_array_to_adjacency_matrix

def load_graphs(json_path):
    """Load theta_file and return both binary support and nonnegative weighted graphs."""
    json_path = Path(json_path)
    with json_path.open("r") as f:
        meta = json.load(f)

    if "theta_file" not in meta:
        raise KeyError(f"'theta_file' is missing: {json_path}")

    theta_path = Path(meta["theta_file"]).expanduser()
    if not theta_path.is_absolute():
        theta_path = (json_path.parent / theta_path).resolve()

    theta = np.load(theta_path)
    theta = convert_array_to_adjacency_matrix(theta)
    if theta.ndim != 2 or theta.shape[0] != theta.shape[1]:
        raise ValueError(f"theta must be a square 2-D array: {theta_path}, shape={theta.shape}")
    if not np.all(np.isfinite(theta)):
        raise ValueError(f"theta contains NaN/Inf: {theta_path}")

    # Binary graph: selected support only.
    A_binary = (theta != 0).astype(np.float64)
    # Weighted graph: magnitude of the selected interaction coefficients.
    # Absolute values are required for Chung's transition matrix, which assumes
    # nonnegative edge weights.
    A_weighted = np.abs(theta).astype(np.float64)

    # Self-loops are excluded from all graph statistics below.
    np.fill_diagonal(A_binary, 0.0)
    np.fill_diagonal(A_weighted, 0.0)
    return A_binary, A_weighted, theta_path


def num_asymmetric_edges(A):
    """Number of unordered node pairs {u,v} with exactly one directed edge present."""
    A = np.asarray(A) != 0
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    asym = np.logical_xor(A, A.T)
    return int(np.count_nonzero(np.triu(asym, k=1)))


def weighted_directional_asymmetry(A):
    """Weighted analogue of edge asymmetry: sum_{u<v} |A_uv - A_vu|."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    if np.any(A < 0):
        raise ValueError("weighted adjacency matrix must be nonnegative")
    return float(np.triu(np.abs(A - A.T), k=1).sum())


def source_sink_imbalance(A):
    """Global source-sink imbalance: sum_j |out_strength_j - in_strength_j|."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    out_degree = A.sum(axis=1)
    in_degree = A.sum(axis=0)
    return float(np.abs(out_degree - in_degree).sum())


def frontal_posterior_flow(A, electrode_names=ELECTRODES_19):
    """
    Signed frontal-posterior directional dominance.

    For a binary graph this is
        [N(F->P) - N(P->F)] / (|F| |P|).
    For a weighted graph, N is replaced by total edge weight.

    Positive values indicate frontal-to-posterior predominance;
    negative values indicate posterior-to-frontal predominance.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    if A.shape[0] != len(electrode_names):
        raise ValueError(
            f"S_FP requires {len(electrode_names)} nodes in the specified electrode order, "
            f"but got {A.shape[0]}"
        )

    idx = {name: i for i, name in enumerate(electrode_names)}
    F = [idx[name] for name in electrode_names if name in FRONTAL_ELECTRODES]
    P = [idx[name] for name in electrode_names if name in POSTERIOR_ELECTRODES]

    fp = float(A[np.ix_(F, P)].sum())
    pf = float(A[np.ix_(P, F)].sum())
    return (fp - pf) / (len(F) * len(P))


def chung_directed_laplacian(A):
    """
    Chung normalized Laplacian for a strongly connected nonnegative directed graph.

    P = D_out^{-1} A
    Phi = diag(pi), where pi^T P = pi^T
    L = I - 1/2 * (Phi^(1/2) P Phi^(-1/2)
                   + Phi^(-1/2) P^T Phi^(1/2))

    Works for both binary and nonnegative weighted adjacency matrices.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.ndim != 2 or A.shape[1] != n:
        raise ValueError("A must be square")
    if n < 2:
        raise ValueError("At least two nodes are required")
    if np.any(~np.isfinite(A)) or np.any(A < 0):
        raise ValueError("A must contain finite nonnegative weights")

    # Strong connectivity is determined by the non-zero support.
    n_comp, _ = connected_components(
        csr_matrix(A), directed=True, connection="strong", return_labels=True
    )
    if n_comp != 1:
        raise ValueError(f"directed graph is not strongly connected ({n_comp} SCCs)")

    out_degree = A.sum(axis=1)
    if np.any(out_degree <= 0):
        raise ValueError("directed graph contains a zero-outdegree node")

    P = A / out_degree[:, None]

    # Left stationary distribution: eigenvector of P.T for eigenvalue 1.
    evals, evecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(evals - 1.0)))
    pi = np.real(evecs[:, idx])

    if pi.sum() < 0:
        pi = -pi
    pi = np.abs(pi)
    if not np.all(np.isfinite(pi)) or pi.sum() <= 0:
        raise ValueError("failed to obtain a valid stationary distribution")
    pi = pi / pi.sum()
    if np.any(pi <= 0):
        raise ValueError("stationary distribution is not strictly positive")

    sqrt_pi = np.sqrt(pi)
    S = (sqrt_pi[:, None] * P) / sqrt_pi[None, :]
    L = np.eye(n) - 0.5 * (S + S.T)
    return 0.5 * (L + L.T)


def lambda2_chung(A):
    L = chung_directed_laplacian(A)
    eigvals = np.linalg.eigvalsh(L)
    eigvals.sort()
    eigvals[np.abs(eigvals) < 1e-12] = 0.0
    return float(eigvals[1])


def build_metric_dataframe(root, band, group_by_subject, states=STATES):
    """
    Read <root>/<subject>/<band>/<state>/best_model_by_plic.json for each subject/state.
    Returns one row per subject x state with parallel binary and weighted graph metrics.
    """
    root = Path(root)
    rows = []

    for subject, group in group_by_subject.items():
        for state in states:
            json_path = root / str(subject) / band / state / "best_model_by_plic.json"
            if not json_path.exists():
                raise FileNotFoundError(json_path)

            A_binary, A_weighted, theta_path = load_graphs(json_path)

            nasym_binary = num_asymmetric_edges(A_binary)
            asym_weighted = weighted_directional_asymmetry(A_weighted)
            s_imb_binary = source_sink_imbalance(A_binary)
            s_imb_weighted = source_sink_imbalance(A_weighted)
            s_fp_binary = frontal_posterior_flow(A_binary)
            s_fp_weighted = frontal_posterior_flow(A_weighted)

            try:
                lam2_binary = lambda2_chung(A_binary)
            except ValueError as exc:
                warnings.warn(
                    f"lambda2_binary=NaN for subject={subject}, state={state}: {exc}"
                )
                lam2_binary = np.nan

            try:
                lam2_weighted = lambda2_chung(A_weighted)
            except ValueError as exc:
                warnings.warn(
                    f"lambda2_weighted=NaN for subject={subject}, state={state}: {exc}"
                )
                lam2_weighted = np.nan

            rows.append({
                "patient_ID": str(subject),
                "group": group,
                "state": state,
                "lambda2_binary": lam2_binary,
                "lambda2_weighted": lam2_weighted,
                "num_asymmetric_edges_binary": nasym_binary,
                "directional_asymmetry_weighted": asym_weighted,
                "S_imb_binary": s_imb_binary,
                "S_imb_weighted": s_imb_weighted,
                "S_FP_binary": s_fp_binary,
                "S_FP_weighted": s_fp_weighted,
                "n_nodes": int(A_binary.shape[0]),
                "n_edges_binary": int(A_binary.sum()),
                "total_edge_weight": float(A_weighted.sum()),
                "theta_file": str(theta_path),
            })

    df = pd.DataFrame(rows)
    # Anscombe transform is used only for the binary asymmetric-edge count.
    df["num_asymmetric_edges_binary_anscombe"] = 2.0 * np.sqrt(
        df["num_asymmetric_edges_binary"].astype(float) + 3.0 / 8.0
    )

    df["patient_ID"] = df["patient_ID"].astype("category")
    df["group"] = pd.Categorical(df["group"], categories=["drowsy", "responsive"])
    df["state"] = pd.Categorical(df["state"], categories=states, ordered=True)
    return df


def _effect_code_levels(cat_series):
    cat = cat_series.astype("category")
    levels = list(cat.cat.categories)
    n = len(cat)
    if len(levels) <= 1:
        return np.empty((n, 0)), []

    base_level = levels[-1]
    cols, names = [], []
    for lev in levels[:-1]:
        col = np.zeros(n, dtype=float)
        col[cat == lev] = 1.0
        col[cat == base_level] = -1.0
        cols.append(col[:, None])
        names.append(f"{cat_series.name}[{lev}]-{base_level}")
    return np.hstack(cols), names


def _build_design_matrix(dfw, include_group=True, include_state=True, include_inter=True):
    n = len(dfw)
    group = dfw["group"].astype("category")
    state = dfw["state"].astype("category")
    subject = dfw["subject"].astype("category")
    group_levels = list(group.cat.categories)

    cols = [np.ones((n, 1), dtype=float)]
    names = ["Intercept"]

    if include_group:
        Xg, ng = _effect_code_levels(group)
        cols.append(Xg)
        names.extend([f"group:{x}" for x in ng])
    else:
        Xg = np.empty((n, 0))

    if include_state:
        Xs, ns = _effect_code_levels(state)
        cols.append(Xs)
        names.extend([f"state:{x}" for x in ns])
    else:
        Xs = np.empty((n, 0))

    if include_inter and include_group and include_state:
        inter_cols = []
        for gi in range(Xg.shape[1]):
            for sj in range(Xs.shape[1]):
                inter_cols.append((Xg[:, gi] * Xs[:, sj])[:, None])
                names.append(f"inter:g{gi}*s{sj}")
        if inter_cols:
            cols.append(np.hstack(inter_cols))

    # Subject fixed effects, sum-to-zero within each group.
    subj_cols = []
    for g in group_levels:
        mask_g = group == g
        subj_in_g = list(dfw.loc[mask_g, "subject"].unique())
        if len(subj_in_g) <= 1:
            continue
        base_subj = subj_in_g[-1]
        for s in subj_in_g[:-1]:
            col = np.zeros(n, dtype=float)
            col[mask_g & (subject == s)] = 1.0
            col[mask_g & (subject == base_subj)] = -1.0
            subj_cols.append(col[:, None])
            names.append(f"sub({g})[{s}]-{base_subj}")
    if subj_cols:
        cols.append(np.hstack(subj_cols))

    return np.hstack(cols), names


def _fit_ols(X, y):
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    RSS = float(resid @ resid)
    n = len(y)
    if RSS <= 0:
        raise ValueError("RSS <= 0; Gaussian log-likelihood is undefined")
    sigma2 = RSS / n
    ll = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)
    return {"beta": beta, "RSS": RSS, "sigma2": sigma2, "ll": ll, "rank": rank}


def lrt_anova_two_way_repeated(df, y_col, group_col="group", state_col="state", subject_col="patient_ID"):
    """Gaussian LRT for group, state, and group:state with subject fixed effects."""
    dfw = df[[y_col, group_col, state_col, subject_col]].dropna().copy()
    dfw = dfw.rename(columns={y_col: "y", group_col: "group", state_col: "state", subject_col: "subject"})
    for c in ["group", "state", "subject"]:
        dfw[c] = dfw[c].astype("category")

    y = dfw["y"].to_numpy(dtype=float)

    X_full_int, _ = _build_design_matrix(dfw, True, True, True)
    X_full_main, _ = _build_design_matrix(dfw, True, True, False)
    X_no_group, _ = _build_design_matrix(dfw, False, True, False)
    X_no_state, _ = _build_design_matrix(dfw, True, False, False)

    fits = {name: _fit_ols(X, y) for name, X in {
        "full_int": X_full_int,
        "full_main": X_full_main,
        "no_group": X_no_group,
        "no_state": X_no_state,
    }.items()}

    tests = [
        ("group:state", "full_int", "full_main"),
        ("group", "full_main", "no_group"),
        ("state", "full_main", "no_state"),
    ]
    rows = []
    for effect, full, reduced in tests:
        LR = max(0.0, 2.0 * (fits[full]["ll"] - fits[reduced]["ll"]))
        df_diff = fits[full]["rank"] - fits[reduced]["rank"]
        p = chi2.sf(LR, df_diff) if df_diff > 0 else np.nan
        rows.append({
            "effect": effect,
            "LR": LR,
            "df": df_diff,
            "p_value": p,
            "ll_full": fits[full]["ll"],
            "ll_reduced": fits[reduced]["ll"],
            "n_obs": len(dfw),
        })
    return pd.DataFrame(rows).set_index("effect")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./logs/human")
    p.add_argument("--band", default="alpha")
    p.add_argument("--drowsy", nargs="+", required=True, help="subject directory IDs in drowsy group")
    p.add_argument("--responsive", nargs="+", required=True, help="subject directory IDs in responsive group")
    p.add_argument("--csv-out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    overlap = set(args.drowsy) & set(args.responsive)
    if overlap:
        raise ValueError(f"Subjects assigned to both groups: {sorted(overlap)}")

    group_by_subject = {str(x): "drowsy" for x in args.drowsy}
    group_by_subject.update({str(x): "responsive" for x in args.responsive})

    df = build_metric_dataframe(args.root, args.band, group_by_subject)
    print("\n=== Extracted graph metrics ===")
    print(df[[
        "patient_ID", "group", "state",
        "lambda2_binary", "lambda2_weighted",
        "num_asymmetric_edges_binary",
        "num_asymmetric_edges_binary_anscombe",
        "directional_asymmetry_weighted",
        "S_imb_binary", "S_imb_weighted",
        "S_FP_binary", "S_FP_weighted",
        "n_nodes", "n_edges_binary", "total_edge_weight"
    ]].to_string(index=False))

    if args.csv_out:
        df.to_csv(args.csv_out, index=False)
        print(f"\nSaved metrics to: {args.csv_out}")

    # Keep the original 12-test correction logic separately for the binary and
    # weighted representations: 4 metrics x 3 omnibus effects in each family.
    metric_specs = {
        "binary": [
            ("lambda2 (binary)", "lambda2_binary"),
            ("num_asymmetric_edges (binary; Anscombe transformed)",
             "num_asymmetric_edges_binary_anscombe"),
            ("S_imb (binary)", "S_imb_binary"),
            ("S_FP (binary)", "S_FP_binary"),
        ],
        "weighted": [
            ("lambda2 (weighted)", "lambda2_weighted"),
            ("directional asymmetry (weighted)", "directional_asymmetry_weighted"),
            ("S_imb (weighted)", "S_imb_weighted"),
            ("S_FP (weighted)", "S_FP_weighted"),
        ],
    }

    corrected = []
    for representation, specs in metric_specs.items():
        for label, metric in specs:
            res = lrt_anova_two_way_repeated(df, metric)
            # 4 metrics x 3 omnibus tests = 12 tests within each representation.
            res["p_bonferroni_12"] = np.minimum(1.0, 12.0 * res["p_value"])
            corrected.append(res["p_bonferroni_12"].to_numpy())
            print(f"\n=== Gaussian LRT [{representation}]: {label} ===")
            print(res)

if __name__ == "__main__":
    main()