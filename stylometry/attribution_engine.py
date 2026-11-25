"""
Module 3: attribution_engine.py
================================
Scores disputed Madnun texts against learned Dirichlet profiles,
fuses multiview posteriors via log-linear pooling, aggregates to
book level, and computes uncertainty metrics (entropy, Bayes factors).
Also runs the "blurry collective" control (with vs without Ikhwan al-Safa).

Calibration (step 4): the pooling coefficients beta_m (one per view; they set both the view weights
and the temperature, see fit_pooling_weights) are fitted on Cal_6 and then held
fixed for Test_6 and the Madnun texts, so no reported Test metric is computed on data they were
fitted to. Chunk-level runs have no Cal_6 and fall back to fitting on Test_6 (pre-fix baseline
only); test6_metrics.json records which split was used ("calibration_split").

Inputs (from Module 2):
 - pipeline_output/dirichlet_profiles.pkl   (α vectors per author/view)
 - pipeline_output/estimated_alpha0.pkl     (α₀ scalars per author/view)
 - pipeline_output/base_frequencies.pkl     (f vectors per author/view)

Inputs (from Module 1; only the views in VIEW_NAMES are read):
 - pipeline_output/{Cal_6,Test_6,Madnun}_V{1-3}_*.npz   (sparse count matrices)
 - pipeline_output/{Cal_6,Test_6,Madnun}_metadata.csv, *_authors.csv

Outputs ("" = all authors, "_5author" = without Ikhwan):
 - madnun_chunk_posteriors{,_5author}.csv    calibrated chunk probabilities
 - madnun_chunk_logpost_raw{,_5author}.csv   raw (T = 1) fused chunk log-posteriors
 - madnun_book_results{,_5author}.csv        calibrated book-level results
 - madnun_book_results_raw{,_5author}.csv    raw (T = 1) book-level results
 - test6_chunk_predictions_{6,5}author.csv
 - test6_chunk_logpost_raw_{6,5}author.csv   raw (T = 1) fused Test log-posteriors, all authors
 - test6_book_results[_raw]_{6,5}author.csv  Test books aggregated like the Madnun books, with true
                                             author, correct, and the P / log BF decision rule
 - test6_metrics.json                        raw and calibrated Test metrics, T, calibration split,
                                             book_level (the decision rule on the Test books)
 - view_weights.json, view_weights_5author.json   normalised beta (T = 1 / sum(beta))
"""

import numpy as np
import pandas as pd
import joblib
import json
import warnings
import time
from pathlib import Path
from scipy.sparse import load_npz, csr_matrix
from scipy.special import gammaln, logsumexp
from collections import defaultdict

warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
from config import PIPELINE_OUTPUT
# Views pooled for attribution: the three base feature spaces only (decided 2026-11-24).
# Views V4-V7 concatenate V1-V3, so pooling all seven counted each base space in four of the
# seven views. Modules 1 and 2 still build and estimate all seven (Module 4 uses V7_all).
VIEW_NAMES = ["V1_char", "V2_stop", "V3_pos"]
# Default equal weights for log-linear pooling (unused by main(): weights are fitted on Cal_6).
DEFAULT_VIEW_WEIGHTS = {v: 1.0 / len(VIEW_NAMES) for v in VIEW_NAMES}

# Search range for the temperature T, searched on a log10 scale (check_run.py warns if the fitted
# T ends up at a bound). Widened from (0.1, 10.0), which the optimum exceeded.
TEMPERATURE_BOUNDS = (0.01, 10_000.0)

# Book-level decision rule: an attribution is "confident" when the top author has
# P > BOOK_P_THRESHOLD and log BF (top vs runner-up) > BOOK_LOG_BF_THRESHOLD.
#
# Applied to the RAW (T = 1) book statistic (decided 2026-11-25, "option A"). The book statistic is
# the renormalised mean of chunk log-posteriors, which does not accumulate evidence with book length;
# on the calibrated scale (raw / T) no Test book can reach the thresholds (max log BF 1.68 at
# T = 5.8), so a calibrated rule would call every book inconclusive by construction. On the raw
# scale the thresholds are decision cut-offs, not probabilities (4.6 loses its Jeffreys meaning);
# their reliability is the empirical precision on the Test books (test6_book_results_raw*.csv).
# The choice of scale was made after seeing the Test results (disclosed in the paper). Calibrated
# book values are still written and reported. A book-level calibration fitted on Cal books
# (evidence summed and scaled by c * n^gamma) is future work ("option B").
BOOK_P_THRESHOLD = 0.85
BOOK_LOG_BF_THRESHOLD = 4.6
BOOK_DECISION_SCALE = "raw"


# ==============================================================================
# DATA LOADING
# ==============================================================================
def load_module2_artifacts():
    """Load Dirichlet profiles, α₀ values, and base frequencies from Module 2."""
    print("Loading Module 2 artifacts...")
    profiles = joblib.load(PIPELINE_OUTPUT / "dirichlet_profiles.pkl")
    alpha0_dict = joblib.load(PIPELINE_OUTPUT / "estimated_alpha0.pkl")
    base_freqs = joblib.load(PIPELINE_OUTPUT / "base_frequencies.pkl")
    print(f"  Loaded profiles for {len(profiles)} authors across {len(VIEW_NAMES)} views")
    return profiles, alpha0_dict, base_freqs


def load_sparse_matrices(prefix):
    """Load the 7 view matrices for a given data split (e.g., 'Madnun' or 'Test_6')."""
    matrices = {}
    for view in VIEW_NAMES:
        path = PIPELINE_OUTPUT / f"{prefix}_{view}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing matrix: {path}")
        matrices[view] = load_npz(path)
        print(f"  Loaded {prefix}_{view}: shape {matrices[view].shape}")
    return matrices


def load_metadata(prefix):
    """Load chunk metadata and author labels for a given split."""
    meta = pd.read_csv(PIPELINE_OUTPUT / f"{prefix}_metadata.csv")
    authors_path = PIPELINE_OUTPUT / f"{prefix}_authors.csv"
    if authors_path.exists():
        authors = pd.read_csv(authors_path, header=None, names=["author"])["author"].values
    else:
        authors = None
    return meta, authors


# ==============================================================================
# CORE SCORING: LOG-MARGINAL LIKELIHOOD
# ==============================================================================
def compute_log_marginal_likelihoods(X, alpha_profile, alpha0):
    """
    Compute log P(x | author) for every chunk in X against a single author's profile.
    
    Math:
      log P(x | α) = log Γ(α₀) - log Γ(N + α₀) + Σᵢ [log Γ(xᵢ + αᵢ) - log Γ(αᵢ)]
    
    Exploits sparsity: for xᵢ = 0, the inner term is 0, so we only compute
    for non-zero entries.
    
    Parameters:
    -----------
    X : scipy.sparse.csr_matrix, shape (C, V)
        Count matrix for C chunks.
    alpha_profile : numpy.ndarray, shape (V,)
        Dirichlet parameter vector α = α₀ · f + ε.
    alpha0 : float
        Scalar concentration parameter for this author.
    
    Returns:
    --------
    numpy.ndarray, shape (C,)
        Log-marginal likelihood for each chunk.
    """
    X_csr = X.tocsr()
    C, V = X_csr.shape
    
    # Chunk lengths (total counts per chunk)
    N = np.asarray(X_csr.sum(axis=1)).flatten().astype(np.float64)
    
    # Author-specific term: log Γ(α₀) - log Γ(N + α₀)
    # This is NOT constant across authors because α₀ varies per author.
    term_author = gammaln(alpha0) - gammaln(N + alpha0)  # shape: (C,)
    
    # Precompute log Γ(αᵢ) for all features (shape: V,)
    log_gamma_alpha = gammaln(alpha_profile)
    
    # For non-zero entries, compute log Γ(xᵢ + αᵢ) - log Γ(αᵢ)
    # Use sparse iteration for efficiency
    term_feature_sum = np.zeros(C, dtype=np.float64)
    
    for row_idx in range(C):
        start, end = X_csr.indptr[row_idx], X_csr.indptr[row_idx + 1]
        if start == end:
            continue  # Empty row
        col_indices = X_csr.indices[start:end]
        values = X_csr.data[start:end].astype(np.float64)
        # log Γ(xᵢ + αᵢ) - log Γ(αᵢ) for non-zero xᵢ
        term_feature_sum[row_idx] = np.sum(
            gammaln(values + alpha_profile[col_indices]) - log_gamma_alpha[col_indices]
        )
    
    return term_author + term_feature_sum


def score_all_authors(X, profiles, alpha0_dict, authors_list, view):
    """
    Score every chunk in X against every author.
    
    Returns:
    --------
    numpy.ndarray, shape (C, K)
        Log-marginal likelihood for each chunk × author.
    """
    C = X.shape[0]
    K = len(authors_list)
    log_likelihoods = np.zeros((C, K), dtype=np.float64)
    
    for k, author in enumerate(authors_list):
        alpha_profile = profiles[author][view]
        alpha0 = alpha0_dict[(author, view)]
        log_likelihoods[:, k] = compute_log_marginal_likelihoods(X, alpha_profile, alpha0)
    
    return log_likelihoods


# ==============================================================================
# POSTERIOR COMPUTATION & MULTIVIEW FUSION
# ==============================================================================
def compute_view_posteriors(log_likelihoods):
    """
    Convert log-likelihoods to posterior probabilities via softmax.
    Assumes uniform prior P(a) = 1/K.
    
    Parameters:
    -----------
    log_likelihoods : numpy.ndarray, shape (C, K)
    
    Returns:
    --------
    numpy.ndarray, shape (C, K)
        Posterior probabilities (sum to 1 across authors for each chunk).
    """
    # Log-sum-exp trick for numerical stability
    log_normalizer = logsumexp(log_likelihoods, axis=1, keepdims=True)
    log_posteriors = log_likelihoods - log_normalizer
    return np.exp(log_posteriors)


def compute_view_log_posteriors(log_likelihoods):
    """
    Log-posteriors under a uniform prior, computed directly in log space.
    Unlike np.log(compute_view_posteriors(...) + 1e-300), this does not clip very unlikely authors
    at about -690, which matters once the posteriors are divided by a large temperature T.
    """
    return log_likelihoods - logsumexp(log_likelihoods, axis=1, keepdims=True)


def fuse_views_multiview(chunk_log_posteriors_by_view, weights):
    """
    Log-linear pooling: combine posteriors from multiple views.
    
    Math:
      log P_final(a | x) = Σ_m w_m · log P_m(a | x) - log Z
    
    Parameters:
    -----------
    chunk_log_posteriors_by_view : dict
        {view_name: numpy.ndarray of shape (C, K)} containing LOG posteriors.
    weights : dict
        {view_name: float} weight for each view.
    
    Returns:
    --------
    numpy.ndarray, shape (C, K)
        Fused posterior probabilities.
    """
    views = list(chunk_log_posteriors_by_view.keys())
    C, K = chunk_log_posteriors_by_view[views[0]].shape
    
    # Weighted sum of log-posteriors
    fused_log = np.zeros((C, K), dtype=np.float64)
    for view in views:
        w = weights[view]
        fused_log += w * chunk_log_posteriors_by_view[view]
    
    # Normalize via softmax
    log_normalizer = logsumexp(fused_log, axis=1, keepdims=True)
    fused_log_normalized = fused_log - log_normalizer
    return np.exp(fused_log_normalized), fused_log_normalized


# ==============================================================================
# BOOK-LEVEL AGGREGATION
# ==============================================================================
def aggregate_to_book_level(chunk_log_posteriors, metadata, authors_list):
    """
    Aggregate chunk-level log-posteriors to book-level by averaging.
    
    Averaging log-posteriors is equivalent to multiplying probabilities
    but numerically stable and normalizes for book length.
    
    Parameters:
    -----------
    chunk_log_posteriors : numpy.ndarray, shape (C, K)
    metadata : pandas.DataFrame with 'book' column
    authors_list : list of author names
    
    Returns:
    --------
    dict: {book_name: {'log_posteriors': array(K,), 'n_chunks': int}}
    """
    books = metadata['book'].unique()
    book_results = {}
    
    for book in books:
        mask = metadata['book'].values == book
        book_chunks = chunk_log_posteriors[mask]
        # Average log-posteriors across chunks
        avg_log = book_chunks.mean(axis=0)
        # Normalize to get final book-level posterior
        log_norm = logsumexp(avg_log)
        book_posterior = np.exp(avg_log - log_norm)
        
        book_results[book] = {
            'log_posteriors': avg_log,
            'posterior': book_posterior,
            'n_chunks': int(mask.sum())
        }
    
    return book_results


# ==============================================================================
# UNCERTAINTY METRICS
# ==============================================================================
def compute_entropy(posterior):
    """Shannon entropy of a probability distribution (in nats)."""
    # Filter out zeros to avoid log(0)
    p = posterior[posterior > 0]
    return -np.sum(p * np.log(p))


def compute_bayes_factor(log_posterior):
    """
    Compute log Bayes Factor: log P(top) - log P(runner-up), from LOG posteriors
    (normalised or not; the normaliser cancels). Working in logs keeps it finite when the
    runner-up's probability underflows to 0.
    Also returns the top and runner-up author indices.
    """
    sorted_idx = np.argsort(log_posterior)[::-1]
    top_idx = sorted_idx[0]
    runner_up_idx = sorted_idx[1]
    log_bf = log_posterior[top_idx] - log_posterior[runner_up_idx]
    return log_bf, top_idx, runner_up_idx

def optimize_and_apply_temperature(fused_log_posteriors, true_indices=None, T_opt=1.0):
    """
    Optimizes temperature T on a validation set (if true_indices provided),
    then applies it to the log-posteriors to calibrate them.
    """
    from scipy.special import logsumexp
    from scipy.optimize import minimize_scalar

    # 1. Optimize T if true labels are provided (Validation set)
    if true_indices is not None:
        def nll_objective(log10_T):
            scaled_log = fused_log_posteriors / 10.0 ** log10_T
            log_norm = logsumexp(scaled_log, axis=1, keepdims=True)
            calibrated_log = scaled_log - log_norm
            return -np.mean(calibrated_log[np.arange(len(true_indices)), true_indices])
        
        # Search log10(T): treats "2x too small" and "2x too large" alike over a wide range
        result = minimize_scalar(nll_objective, method='bounded',
                                 bounds=tuple(np.log10(TEMPERATURE_BOUNDS)))
        T_opt = 10.0 ** result.x
        print(f"  ✓ Optimized Temperature T = {T_opt:.3f}")

    # 2. Apply Temperature Scaling
    scaled_log = fused_log_posteriors / T_opt
    log_norm = logsumexp(scaled_log, axis=1, keepdims=True)
    calibrated_log_posteriors = scaled_log - log_norm
    calibrated_posteriors = np.exp(calibrated_log_posteriors)
    
    return calibrated_posteriors, calibrated_log_posteriors, T_opt

# ==============================================================================
# PER-SPLIT SCORING (scored once, reused for the pooling fit and the metrics)
# ==============================================================================
def score_views(matrices, profiles, alpha0_dict, authors_list):
    """Per-view log-posteriors {view: (C, K)} for every chunk, uniform prior over authors_list."""
    out = {}
    for view in VIEW_NAMES:
        log_liks = score_all_authors(matrices[view], profiles, alpha0_dict, authors_list, view)
        out[view] = compute_view_log_posteriors(log_liks)
    return out


def restrict_authors(view_log_posteriors, all_authors, authors_subset):
    """Drop candidate columns and renormalise each view (posterior under a smaller candidate set)."""
    idx = [all_authors.index(a) for a in authors_subset]
    out = {}
    for view, lp in view_log_posteriors.items():
        sub = lp[:, idx]
        out[view] = sub - logsumexp(sub, axis=1, keepdims=True)
    return out


def labelled_rows(split_authors, authors_list):
    """Mask of chunks whose true author is a candidate, and their candidate indices."""
    author_to_idx = {a: i for i, a in enumerate(authors_list)}
    mask = np.array([a in author_to_idx for a in split_authors])
    true_idx = np.array([author_to_idx[a] for a in split_authors[mask]], dtype=int)
    return mask, true_idx


# ==============================================================================
# POOLING COEFFICIENTS: VIEW WEIGHTS AND TEMPERATURE (fitted on the calibration split)
# ==============================================================================
def fit_pooling_weights(view_log_posteriors, split_authors, authors_list, split_name):
    """
    Fitted log-linear pooling (2026-11-25; replaces inverse-entropy weights + a single T).

    Fits one non-negative coefficient per view, beta_m, by minimising the negative log-likelihood
    of the true author on split_name (Cal_6 for book-level runs):

        log P(a | x) = sum_m beta_m * log P_m(a | x) - log Z

    The NLL is convex in beta (log-sum-exp of a linear function), so the optimum is global. Each
    beta_m both calibrates its view and weights it by how well it predicts; inverse-entropy weights
    instead rewarded the most overconfident view.

    Returned in the form the rest of the module uses:
        weights_m = beta_m / sum(beta)   (sum to 1: the "raw", T = 1 pooled posterior)
        T         = 1 / sum(beta)        (calibrated = raw / T, i.e. exactly the fitted pool)
    Also returns a diagnostic dict: beta, and each view's own temperature fitted alone.
    """
    from scipy.optimize import minimize

    mask, true_idx = labelled_rows(split_authors, authors_list)
    if mask.sum() == 0:
        raise SystemExit(f"ERROR: no {split_name} chunks belong to the candidate authors.")
    n = int(mask.sum())
    L = np.stack([view_log_posteriors[v][mask] for v in VIEW_NAMES])   # (M, n, K)
    rows = np.arange(n)
    print(f"\n  Fitting pooling coefficients on {split_name} ({n} chunks, {len(authors_list)} authors)...")

    def nll_and_grad(beta):
        fused = np.tensordot(beta, L, axes=1)                            # (n, K)
        log_p = fused - logsumexp(fused, axis=1, keepdims=True)
        p = np.exp(log_p)
        nll = -np.mean(log_p[rows, true_idx])
        # d/d beta_m of -log p_true = -(L_m[true] - sum_a p_a L_m[a])
        grad = -np.mean(L[:, rows, true_idx] - np.einsum('nk,mnk->mn', p, L), axis=1)
        return nll, grad

    # Start from equal weights at T = 1/len(views), i.e. no prior preference among views
    beta0 = np.full(len(VIEW_NAMES), 1.0 / (len(VIEW_NAMES) * 10.0))
    res = minimize(nll_and_grad, beta0, jac=True, method='L-BFGS-B',
                   bounds=[(0.0, None)] * len(VIEW_NAMES))
    if not res.success:
        print(f"  WARNING: pooling fit did not report convergence: {res.message}")
    beta = res.x
    if beta.sum() <= 0:
        raise SystemExit("ERROR: all pooling coefficients are zero; no view is informative.")

    weights = {v: float(b / beta.sum()) for v, b in zip(VIEW_NAMES, beta)}
    T_opt = float(1.0 / beta.sum())

    # Diagnostic: each view calibrated on its own (how overconfident is it?)
    per_view_T = {}
    for m, v in enumerate(VIEW_NAMES):
        _, _, per_view_T[v] = optimize_and_apply_temperature(L[m], true_indices=true_idx)
    diag = {'beta': {v: float(b) for v, b in zip(VIEW_NAMES, beta)},
            'per_view_temperature': {v: float(t) for v, t in per_view_T.items()},
            'cal_nll': float(res.fun), 'n_chunks': n, 'fitted_on': split_name}

    print(f"  {'view':10s}{'beta':>12s}{'weight':>10s}{'T alone':>10s}")
    for v in VIEW_NAMES:
        print(f"  {v:10s}{diag['beta'][v]:12.5f}{weights[v]:10.3f}{per_view_T[v]:10.1f}")
    print(f"  Effective T = 1 / sum(beta) = {T_opt:.3f}; {split_name} NLL = {res.fun:.4f}")
    return weights, T_opt, diag


# ==============================================================================
# TEST SET VALIDATION (T and weights fixed; nothing is fitted here)
# ==============================================================================
def classification_metrics(log_posteriors, true_idx):
    """MAP accuracy, mean log-loss and mean Brier score from (C, K) log-posteriors."""
    probs = np.exp(log_posteriors)
    n, K = probs.shape
    onehot = np.zeros((n, K)); onehot[np.arange(n), true_idx] = 1.0
    return {
        'map_accuracy': float(np.mean(np.argmax(probs, axis=1) == true_idx)),
        'avg_log_loss': float(-np.mean(log_posteriors[np.arange(n), true_idx])),
        'avg_brier_score': float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
    }


def validate_on_test_set(view_log_posteriors, test_meta, test_authors, authors_list, weights,
                         T_opt, calibration_split, output_suffix=""):
    """
    Evaluate on Test_6 with the weights and T already fitted on calibration_split.
    Reports raw (T = 1) and calibrated metrics.
    """
    print("\n" + "=" * 70)
    print(f"VALIDATING ON TEST_6 ({len(authors_list)} authors; T and weights from {calibration_split})")
    print("=" * 70)

    mask, true_idx = labelled_rows(test_authors, authors_list)
    print(f"  Using {mask.sum()}/{len(test_authors)} test chunks (true author among candidates)")
    fused = {v: lp[mask] for v, lp in view_log_posteriors.items()}
    _, raw_log = fuse_views_multiview(fused, weights)
    calibrated_posteriors, calibrated_log, _ = optimize_and_apply_temperature(raw_log, T_opt=T_opt)

    raw = classification_metrics(raw_log, true_idx)
    cal = classification_metrics(calibrated_log, true_idx)

    test_pred_df = test_meta[mask].copy().reset_index(drop=True)
    test_pred_df['true_author'] = test_authors[mask]
    test_pred_df['predicted_author'] = [authors_list[i] for i in np.argmax(calibrated_log, axis=1)]
    test_pred_df['p_true_author'] = calibrated_posteriors[np.arange(len(true_idx)), true_idx]
    test_pred_df['p_true_author_raw'] = np.exp(raw_log[np.arange(len(true_idx)), true_idx])
    test_pred_df.to_csv(PIPELINE_OUTPUT / f"test6_chunk_predictions{output_suffix}.csv", index=False)
    print("  ✓ Saved test6_chunk_predictions.csv for calibration plot")

    # Full raw (T = 1) log-posteriors, one column per author (reliability diagrams; any subset of
    # Test chunks can be re-aggregated; calibrated = renormalise(logpost_raw / T))
    raw_df = test_meta[mask].copy().reset_index(drop=True)
    raw_df['true_author'] = test_authors[mask]
    for i, author in enumerate(authors_list):
        raw_df[f"logpost_{author}"] = raw_log[:, i]
    raw_df.to_csv(PIPELINE_OUTPUT / f"test6_chunk_logpost_raw{output_suffix}.csv", index=False)

    book_level = validate_book_rule(raw_log, calibrated_log, test_pred_df, authors_list, output_suffix)

    # Top-level keys keep the calibrated values (read by check_run.py and earlier notebooks)
    metrics = {
        **cal,
        'raw': raw,
        'calibrated': cal,
        'n_test_chunks': int(mask.sum()),
        'n_authors': len(authors_list),
        'optimal_temperature': float(T_opt),
        'calibration_split': calibration_split,
        'book_level': book_level,
    }
    print(f"  {'':18s}{'raw (T=1)':>12s}{'calibrated':>12s}")
    for k, label in [('map_accuracy', 'MAP accuracy'), ('avg_log_loss', 'Avg log-loss'),
                     ('avg_brier_score', 'Avg Brier')]:
        print(f"  {label:18s}{raw[k]:12.4f}{cal[k]:12.4f}")
    return metrics


def validate_book_rule(raw_log, calibrated_log, test_pred_df, authors_list, output_suffix=""):
    """
    Apply the Madnun book-level procedure to the Test_6 books, whose authors are known.

    Each Test book is aggregated exactly as a Madnun book (book_table: renormalised mean of chunk
    log-posteriors), then judged by the decision rule (P > BOOK_P_THRESHOLD and
    log BF > BOOK_LOG_BF_THRESHOLD). Answers: how often is the top author right, and how often does
    the rule declare a confident attribution that is wrong?

    Writes test6_book_results{sfx}.csv (calibrated) and test6_book_results_raw{sfx}.csv (T = 1),
    one row per Test book with its true author. Returns summary counts for test6_metrics.json.
    """
    true_by_book = test_pred_df.groupby('book')['true_author'].agg(lambda s: s.iloc[0])
    summary = {'p_threshold': BOOK_P_THRESHOLD, 'log_bf_threshold': BOOK_LOG_BF_THRESHOLD,
               'decision_scale': BOOK_DECISION_SCALE}
    for scale, log_post in [('calibrated', calibrated_log), ('raw', raw_log)]:
        df = book_table(log_post, test_pred_df, authors_list)
        df.insert(1, 'true_author', df['book'].map(true_by_book))
        df['correct'] = df['top_author'] == df['true_author']
        df['passes_p'] = df['top_prob'] > BOOK_P_THRESHOLD
        df['passes_bf'] = df['log_bayes_factor'] > BOOK_LOG_BF_THRESHOLD
        df['confident'] = df['passes_p'] & df['passes_bf']
        sfx = "" if scale == 'calibrated' else "_raw"
        df.to_csv(PIPELINE_OUTPUT / f"test6_book_results{sfx}{output_suffix}.csv", index=False)
        n_conf = int(df['confident'].sum())
        n_conf_ok = int((df['confident'] & df['correct']).sum())
        summary[scale] = {
            'n_books': int(len(df)),
            'book_accuracy': float(df['correct'].mean()),
            'n_confident': n_conf,
            'n_confident_correct': n_conf_ok,
            'n_confident_wrong': n_conf - n_conf_ok,
            'confident_precision': float(n_conf_ok / n_conf) if n_conf else None,
            'n_wrong_books': int((~df['correct']).sum()),
        }
    c, r = summary['calibrated'], summary['raw']
    print(f"\n  Book-level rule on Test books (P > {BOOK_P_THRESHOLD}, log BF > {BOOK_LOG_BF_THRESHOLD}; "
          f"decision scale: {BOOK_DECISION_SCALE}):")
    print(f"  {'':26s}{'raw (T=1)':>12s}{'calibrated':>12s}")
    print(f"  {'books':26s}{r['n_books']:12d}{c['n_books']:12d}")
    print(f"  {'top author correct':26s}{r['book_accuracy']:12.3f}{c['book_accuracy']:12.3f}")
    print(f"  {'confident (passes rule)':26s}{r['n_confident']:12d}{c['n_confident']:12d}")
    print(f"  {'confident but WRONG':26s}{r['n_confident_wrong']:12d}{c['n_confident_wrong']:12d}")
    print(f"  ✓ Saved test6_book_results[_raw]{output_suffix}.csv")
    return summary


# ==============================================================================
# MADNUN ATTRIBUTION
# ==============================================================================
def book_table(log_posteriors, meta, authors_list):
    """Book-level results from chunk log-posteriors (renormalised mean, see aggregate_to_book_level)."""
    rows = []
    for book, res in aggregate_to_book_level(log_posteriors, meta, authors_list).items():
        posterior = res['posterior']
        log_bf, top_idx, runner_up_idx = compute_bayes_factor(res['log_posteriors'])
        rows.append({
            'book': book,
            'n_chunks': res['n_chunks'],
            'top_author': authors_list[top_idx],
            'top_prob': float(posterior[top_idx]),
            'runner_up': authors_list[runner_up_idx],
            'runner_up_prob': float(posterior[runner_up_idx]),
            'log_bayes_factor': float(log_bf),
            'posterior_entropy': float(compute_entropy(posterior)),
        })
    return pd.DataFrame(rows)


def run_madnun_attribution(view_log_posteriors, meta, authors_list, weights, T_opt, output_suffix=""):
    """
    Fuse, calibrate and aggregate the Madnun chunks.

    Writes, per candidate set (output_suffix "" = all authors, "_5author" = without Ikhwan):
      madnun_chunk_posteriors{sfx}.csv      calibrated chunk probabilities (as before)
      madnun_chunk_logpost_raw{sfx}.csv     raw (T = 1) fused chunk LOG-posteriors, one column per
                                            author; any subset of chunks can be re-aggregated from
                                            this file (three-way Ma'arij scoring, subset checks),
                                            calibrated = renormalise(logpost_raw / T)
      madnun_book_results{sfx}.csv          calibrated book-level results (as before)
      madnun_book_results_raw{sfx}.csv      raw (T = 1) book-level results
    """
    print(f"\n{'=' * 70}")
    print(f"ATTRIBUTING MADNUN SET ({len(authors_list)} authors, T = {T_opt:.3f})")
    print(f"{'=' * 70}")

    _, raw_log = fuse_views_multiview(view_log_posteriors, weights)
    calibrated_posteriors, calibrated_log, _ = optimize_and_apply_temperature(raw_log, T_opt=T_opt)

    chunk_df = meta.copy()
    for i, author in enumerate(authors_list):
        chunk_df[f"prob_{author}"] = calibrated_posteriors[:, i]
    chunk_df['assigned_author'] = [authors_list[i] for i in np.argmax(calibrated_posteriors, axis=1)]
    chunk_df['max_prob'] = calibrated_posteriors.max(axis=1)
    chunk_df['entropy'] = [compute_entropy(p) for p in calibrated_posteriors]
    chunk_df.to_csv(PIPELINE_OUTPUT / f"madnun_chunk_posteriors{output_suffix}.csv", index=False)

    raw_df = meta.copy()
    for i, author in enumerate(authors_list):
        raw_df[f"logpost_{author}"] = raw_log[:, i]
    raw_df.to_csv(PIPELINE_OUTPUT / f"madnun_chunk_logpost_raw{output_suffix}.csv", index=False)
    print(f"  ✓ Saved chunk posteriors (calibrated) and raw chunk log-posteriors{output_suffix}")

    book_df = book_table(calibrated_log, meta, authors_list)
    book_df.to_csv(PIPELINE_OUTPUT / f"madnun_book_results{output_suffix}.csv", index=False)
    book_raw_df = book_table(raw_log, meta, authors_list)
    book_raw_df.to_csv(PIPELINE_OUTPUT / f"madnun_book_results_raw{output_suffix}.csv", index=False)
    print(f"  ✓ Saved book results (calibrated and raw){output_suffix}")

    print("\n  MADNUN ATTRIBUTION SUMMARY (calibrated):")
    print(book_df.to_string(index=False))
    print("\n  MADNUN ATTRIBUTION SUMMARY (raw, T = 1):")
    print(book_raw_df.to_string(index=False))
    return chunk_df, book_df


def main():
    """Main pipeline for Experiment 2: Madnun Attribution."""
    start_time = time.time()
    print("=" * 70)
    print("MODULE 3: ATTRIBUTION ENGINE")
    print("Scoring Madnun texts and computing uncertainty metrics")
    print("=" * 70)

    profiles, alpha0_dict, base_freqs = load_module2_artifacts()
    authors_list = sorted(list(profiles.keys()))
    authors_5 = [a for a in authors_list if a != "IkhwanSafa"]
    print(f"\nAuthors: {authors_list}")

    # -------------------------------------------------------------------------
    # Calibration split: Cal_6 (book-level runs). Chunk-level runs have no Cal_6; they keep the
    # old behaviour (weights and T fitted on Test_6) and are labelled as such in the metrics.
    # -------------------------------------------------------------------------
    has_cal = (PIPELINE_OUTPUT / f"Cal_6_{VIEW_NAMES[0]}.npz").exists()
    calibration_split = "Cal_6" if has_cal else "Test_6"
    if not has_cal:
        print("\n  NOTE: no Cal_6 split in this run (chunk-level split). Weights and T are fitted on")
        print("  Test_6 and evaluated on Test_6: pre-fix baseline only, not for final results.")

    print("\n" + "=" * 70)
    print("SCORING TEST_6" + (" AND CAL_6" if has_cal else ""))
    print("=" * 70)
    test_matrices = load_sparse_matrices("Test_6")
    test_meta, test_authors = load_metadata("Test_6")
    test_vlp = score_views(test_matrices, profiles, alpha0_dict, authors_list)
    if has_cal:
        cal_matrices = load_sparse_matrices("Cal_6")
        cal_meta, cal_authors = load_metadata("Cal_6")
        cal_vlp = score_views(cal_matrices, profiles, alpha0_dict, authors_list)
    else:
        cal_vlp, cal_authors = test_vlp, test_authors

    madnun_matrices = load_sparse_matrices("Madnun")
    madnun_meta, _ = load_metadata("Madnun")
    madnun_vlp = score_views(madnun_matrices, profiles, alpha0_dict, authors_list)

    # All authors: pooling coefficients (view weights and T together) fitted on the calibration split
    weights, T_6, pool_6 = fit_pooling_weights(cal_vlp, cal_authors, authors_list, calibration_split)
    with open(PIPELINE_OUTPUT / "view_weights.json", 'w') as f:
        json.dump(weights, f, indent=2)
    print(f"\n✓ Saved view weights (fitted on {calibration_split})")
    test_metrics_6 = validate_on_test_set(test_vlp, test_meta, test_authors, authors_list, weights,
                                          T_6, calibration_split, output_suffix="_6author")
    test_metrics_6['pooling'] = pool_6
    run_madnun_attribution(madnun_vlp, madnun_meta, authors_list, weights, T_6, output_suffix="")

    all_metrics = {'test6_6author': test_metrics_6}

    # "Blurry collective" control: without Ikhwan al-Safa, pooling refitted on the same split
    if len(authors_5) < len(authors_list):
        print("\n" + "=" * 70)
        print("BLURRY COLLECTIVE CONTROL: WITHOUT IKHWAN AL-SAFA")
        print("=" * 70)
        cal_vlp_5 = restrict_authors(cal_vlp, authors_list, authors_5)
        test_vlp_5 = restrict_authors(test_vlp, authors_list, authors_5)
        madnun_vlp_5 = restrict_authors(madnun_vlp, authors_list, authors_5)
        weights_5, T_5, pool_5 = fit_pooling_weights(cal_vlp_5, cal_authors, authors_5,
                                                     calibration_split)
        with open(PIPELINE_OUTPUT / "view_weights_5author.json", 'w') as f:
            json.dump(weights_5, f, indent=2)
        all_metrics['test6_5author'] = validate_on_test_set(
            test_vlp_5, test_meta, test_authors, authors_5, weights_5, T_5, calibration_split,
            output_suffix="_5author")
        all_metrics['test6_5author']['pooling'] = pool_5
        run_madnun_attribution(madnun_vlp_5, madnun_meta, authors_5, weights_5, T_5,
                               output_suffix="_5author")
    else:
        print("  WARNING: Ikhwan al-Safa not found in authors list. Skipping the control.")

    with open(PIPELINE_OUTPUT / "test6_metrics.json", 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print("✓ Saved test metrics: test6_metrics.json")

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("MODULE 3 COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"Weights and T fitted on: {calibration_split}")
    print(f"\nOutputs saved to {PIPELINE_OUTPUT}/")
    print("  - madnun_chunk_posteriors[_5author].csv    (calibrated chunk probabilities)")
    print("  - madnun_chunk_logpost_raw[_5author].csv   (raw chunk log-posteriors, for subsets)")
    print("  - madnun_book_results[_5author].csv        (calibrated book-level results)")
    print("  - madnun_book_results_raw[_5author].csv    (raw book-level results)")
    print("  - test6_chunk_predictions_{6,5}author.csv  (Test predictions)")
    print("  - test6_metrics.json                       (raw and calibrated metrics, T)")
    print("  - view_weights.json                        (fitted pooling weights, normalised; T = 1/sum(beta))")
    print("=" * 70)


if __name__ == "__main__":
    main()
