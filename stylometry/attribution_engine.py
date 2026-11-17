"""
Module 3: attribution_engine.py
================================
Scores disputed Madnun texts against learned Dirichlet profiles,
fuses multiview posteriors via log-linear pooling, aggregates to
book level, and computes uncertainty metrics (entropy, Bayes factors).
Also runs the "blurry collective" control (5-author vs 6-author)
and validates on the Test_6 set for calibration metrics.

Inputs (from Module 2):
 - pipeline_output/dirichlet_profiles.pkl   (α vectors per author/view)
 - pipeline_output/estimated_alpha0.pkl     (α₀ scalars per author/view)
 - pipeline_output/base_frequencies.pkl     (f vectors per author/view)

Inputs (from Module 1):
 - pipeline_output/Madnun_V{1-7}_*.npz      (sparse count matrices)
 - pipeline_output/Test_6_V{1-7}_*.npz
 - pipeline_output/Madnun_metadata.csv
 - pipeline_output/Test_6_metadata.csv
 - pipeline_output/Test_6_authors.csv

Outputs:
 - pipeline_output/madnun_chunk_posteriors.csv
 - pipeline_output/madnun_book_results.csv
 - pipeline_output/madnun_chunk_posteriors_5author.csv
 - pipeline_output/madnun_book_results_5author.csv
 - pipeline_output/test6_metrics.json
 - pipeline_output/view_weights.json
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
VIEW_NAMES = [
    "V1_char", "V2_stop", "V3_pos",
    "V4_stop_pos", "V5_stop_char", "V6_pos_char", "V7_all"
]
# Default equal weights for log-linear pooling.
# Can be overridden by entropy-based weighting from Test_6.
DEFAULT_VIEW_WEIGHTS = {v: 1.0 / len(VIEW_NAMES) for v in VIEW_NAMES}

# Search range for the temperature T, searched on a log10 scale (check_run.py warns if the fitted
# T ends up at a bound). Widened from (0.1, 10.0), which the optimum exceeded.
TEMPERATURE_BOUNDS = (0.01, 10_000.0)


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
# TEST SET VALIDATION
# ==============================================================================
def validate_on_test_set(test_matrices, test_meta, test_authors, 
                         profiles, alpha0_dict, authors_list, weights, output_suffix=""):
    """
    Validate the full pipeline on the held-out Test_6 set.
    Computes MAP accuracy, log-loss, and Brier score.
    """
    print("\n" + "=" * 70)
    print("VALIDATING ON TEST_6 SET")
    print("=" * 70)
    
    # Get unique authors in test set
    unique_test_authors = sorted(list(set(test_authors)))
    author_to_idx = {a: i for i, a in enumerate(authors_list)}
    
    # Filter test set to only include chunks from authors in authors_list
    valid_mask = np.array([a in author_to_idx for a in test_authors])
    valid_test_authors = test_authors[valid_mask]
    
    if len(valid_test_authors) == 0:
        print("  WARNING: No test chunks match the current author set!")
        return {
            'map_accuracy': 0.0,
            'avg_log_loss': float('inf'),
            'avg_brier_score': 1.0,
            'n_test_chunks': 0,
            'n_authors': len(authors_list)
        }
    
    print(f"  Using {len(valid_test_authors)}/{len(test_authors)} test chunks")
    print(f"  (Excluded chunks from authors not in candidate set)")
    
    all_chunk_posteriors = []
    
    for view in VIEW_NAMES:
        X_test = test_matrices[view]
        # Only score valid chunks
        X_test_filtered = X_test[valid_mask]
        log_liks = score_all_authors(X_test_filtered, profiles, alpha0_dict, authors_list, view)
        all_chunk_posteriors.append(compute_view_log_posteriors(log_liks))
    
    # Convert to dict for fusion
    view_log_posteriors = {v: all_chunk_posteriors[i] 
                           for i, v in enumerate(VIEW_NAMES)}
    
    # Fuse
    fused_posteriors, fused_log = fuse_views_multiview(view_log_posteriors, weights)

        # Calibrate the test set posteriors
    true_indices = np.array([authors_list.index(a) for a in valid_test_authors])
    calibrated_posteriors, calibrated_log, T_opt = optimize_and_apply_temperature(
        fused_log, true_indices=true_indices
    )

    # Compute metrics using CALIBRATED posteriors
    predicted_authors = [authors_list[i] for i in np.argmax(calibrated_posteriors, axis=1)]
    true_authors = valid_test_authors

    test_pred_df = test_meta[valid_mask].copy().reset_index(drop=True)
    test_pred_df['true_author'] = true_authors
    test_pred_df['predicted_author'] = predicted_authors
    
    # Extract the probability the model assigned to the TRUE author for each chunk
    p_true_author = []
    for i, true_a in enumerate(true_authors):
        true_idx = author_to_idx[true_a]
        p_true_author.append(calibrated_posteriors[i, true_idx])
    test_pred_df['p_true_author'] = p_true_author
    
    test_pred_df.to_csv(PIPELINE_OUTPUT / f"test6_chunk_predictions{output_suffix}.csv", index=False)
    print("  ✓ Saved test6_chunk_predictions.csv for calibration plot")
    
    # MAP accuracy
    correct = sum(1 for p, t in zip(predicted_authors, true_authors) if p == t)
    map_accuracy = correct / len(true_authors)
    
    # Log-loss and Brier score
    log_loss_sum = 0.0
    brier_sum = 0.0
    for i, true_a in enumerate(true_authors):
        true_idx = author_to_idx[true_a]
        log_loss_sum -= calibrated_log[i, true_idx]   # exact, not floored at 1e-300
        # Brier: sum of squared differences
        brier_sum += np.sum((calibrated_posteriors[i] - np.eye(len(authors_list))[true_idx]) ** 2)
    
    avg_log_loss = log_loss_sum / len(true_authors)
    avg_brier = brier_sum / len(true_authors)
    
    metrics = {
        'map_accuracy': float(map_accuracy),
        'avg_log_loss': float(avg_log_loss),
        'avg_brier_score': float(avg_brier),
        'n_test_chunks': len(true_authors),
        'n_authors': len(authors_list),
        'optimal_temperature': float(T_opt)
    }
    
    print(f"  MAP Accuracy:      {map_accuracy:.4f}")
    print(f"  Avg Log-Loss:      {avg_log_loss:.4f}")
    print(f"  Avg Brier Score:   {avg_brier:.4f}")
    
    return metrics, T_opt


def compute_entropy_based_weights(test_matrices, test_meta, test_authors,
                                   profiles, alpha0_dict, authors_list):
    """
    Compute view weights inversely proportional to posterior entropy on Test_6.
    Lower entropy → higher confidence → higher weight.
    """
    print("\nComputing entropy-based view weights from Test_6...")
    view_entropies = {}
    
    for view in VIEW_NAMES:
        X_test = test_matrices[view]
        log_liks = score_all_authors(X_test, profiles, alpha0_dict, authors_list, view)
        posteriors = compute_view_posteriors(log_liks)
        
        # Average entropy across chunks
        entropies = np.array([compute_entropy(p) for p in posteriors])
        avg_entropy = entropies.mean()
        view_entropies[view] = avg_entropy
        print(f"  {view}: avg entropy = {avg_entropy:.4f} nats")
    
    # Inverse entropy weighting
    inv_entropies = {v: 1.0 / (e + 1e-10) for v, e in view_entropies.items()}
    total = sum(inv_entropies.values())
    weights = {v: ie / total for v, ie in inv_entropies.items()}
    
    print("\n  Normalized weights:")
    for v, w in weights.items():
        print(f"    {v}: {w:.4f}")
    
    return weights


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def run_madnun_attribution(prefix, profiles, alpha0_dict, authors_list, 
                           weights, T_opt, output_suffix=""):
    """
    Run the full attribution pipeline for a given data split (e.g., 'Madnun').
    
    Returns chunk-level and book-level results.
    """
    print(f"\n{'=' * 70}")
    print(f"ATTRIBUTING {prefix.upper()} SET ({len(authors_list)} authors)")
    print(f"{'=' * 70}")
    
    # Load matrices and metadata
    matrices = load_sparse_matrices(prefix)
    meta, _ = load_metadata(prefix)
    
    # Score each view
    view_log_posteriors = {}
    for view in VIEW_NAMES:
        print(f"\n  Scoring view: {view}...")
        X = matrices[view]
        log_liks = score_all_authors(X, profiles, alpha0_dict, authors_list, view)
        view_log_posteriors[view] = compute_view_log_posteriors(log_liks)
    
    # Fuse views
    print("\n  Fusing views via log-linear pooling...")
    fused_posteriors, fused_log = fuse_views_multiview(view_log_posteriors, weights)

    # Apply T optimized on test_6
    print(f"\n  Applying Temperature Scaling (T={T_opt:.3f}) to {prefix} posteriors...")
    calibrated_posteriors, calibrated_log, _ = optimize_and_apply_temperature(
        fused_log, T_opt=T_opt, true_indices=None
    )
    
    # Save chunk-level results
    chunk_df = meta.copy()
    for i, author in enumerate(authors_list):
        chunk_df[f"prob_{author}"] = calibrated_posteriors[:, i]
    chunk_df['assigned_author'] = [authors_list[i] for i in np.argmax(calibrated_posteriors, axis=1)]
    chunk_df['max_prob'] = calibrated_posteriors.max(axis=1)
    chunk_df['entropy'] = [compute_entropy(p) for p in calibrated_posteriors]
    
    chunk_out = PIPELINE_OUTPUT / f"{prefix.lower()}_chunk_posteriors{output_suffix}.csv"
    chunk_df.to_csv(chunk_out, index=False)
    print(f"  ✓ Saved chunk posteriors: {chunk_out}")
    
    # Aggregate to book level
    print("\n  Aggregating to book level...")
    book_results = aggregate_to_book_level(calibrated_log, meta, authors_list)
    
    book_rows = []
    for book, res in book_results.items():
        posterior = res['posterior']
        log_bf, top_idx, runner_up_idx = compute_bayes_factor(res['log_posteriors'])
        entropy = compute_entropy(posterior)
        
        book_rows.append({
            'book': book,
            'n_chunks': res['n_chunks'],
            'top_author': authors_list[top_idx],
            'top_prob': float(posterior[top_idx]),
            'runner_up': authors_list[runner_up_idx],
            'runner_up_prob': float(posterior[runner_up_idx]),
            'log_bayes_factor': float(log_bf),
            'posterior_entropy': float(entropy)
        })
    
    book_df = pd.DataFrame(book_rows)
    book_out = PIPELINE_OUTPUT / f"{prefix.lower()}_book_results{output_suffix}.csv"
    book_df.to_csv(book_out, index=False)
    print(f"  ✓ Saved book results: {book_out}")
    
    # Print summary
    print(f"\n  {prefix.upper()} ATTRIBUTION SUMMARY:")
    print(book_df.to_string(index=False))
    
    return chunk_df, book_df


def main():
    """Main pipeline for Experiment 2: Madnun Attribution."""
    start_time = time.time()
    print("=" * 70)
    print("MODULE 3: ATTRIBUTION ENGINE")
    print("Scoring Madnun texts and computing uncertainty metrics")
    print("=" * 70)
    
    # -------------------------------------------------------------------------
    # Step 1: Load Module 2 artifacts
    # -------------------------------------------------------------------------
    profiles, alpha0_dict, base_freqs = load_module2_artifacts()
    
    # Determine the list of authors (keys of profiles)
    authors_list = sorted(list(profiles.keys()))
    print(f"\nAuthors: {authors_list}")
    
    # -------------------------------------------------------------------------
    # Step 2: Load Test_6 for validation and weight computation
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("LOADING TEST_6 FOR VALIDATION")
    print("=" * 70)
    test_matrices = load_sparse_matrices("Test_6")
    test_meta, test_authors = load_metadata("Test_6")
    
    # -------------------------------------------------------------------------
    # Step 3: Compute entropy-based view weights
    # -------------------------------------------------------------------------
    weights = compute_entropy_based_weights(
        test_matrices, test_meta, test_authors,
        profiles, alpha0_dict, authors_list
    )
    
    # Save weights
    weights_out = PIPELINE_OUTPUT / "view_weights.json"
    with open(weights_out, 'w') as f:
        json.dump(weights, f, indent=2)
    print(f"\n✓ Saved view weights: {weights_out}")
    
    # -------------------------------------------------------------------------
    # Step 4: Validate on Test_6 (6-author set)
    # -------------------------------------------------------------------------
    test_metrics_6, T_6 = validate_on_test_set(
        test_matrices, test_meta, test_authors,
        profiles, alpha0_dict, authors_list, weights,
        output_suffix="_6author"
    )
    
    # -------------------------------------------------------------------------
    # Step 5: Run Madnun attribution (6-author set)
    # -------------------------------------------------------------------------
    chunk_df_6, book_df_6 = run_madnun_attribution(
        "Madnun", profiles, alpha0_dict, authors_list, weights, 
        T_opt=T_6, output_suffix=""
    )
    
    # -------------------------------------------------------------------------
    # Step 6: Run "Blurry Collective" control (5-author set, excluding Ikhwan)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BLURRY COLLECTIVE CONTROL: 5-AUTHOR SET (excluding Ikhwan al-Safa)")
    print("=" * 70)
    
    authors_5 = [a for a in authors_list if a != "IkhwanSafa"]
    if len(authors_5) == len(authors_list):
        print("  WARNING: Ikhwan al-Safa not found in authors list. Skipping 5-author control.")
    else:
        # Re-normalize weights for 5-author case (same view weights, just different author set)
        
        # The profiles and alpha0_dict already contain entries for the 5 authors
        
        # Validate Test_6 with 5 authors
        test_metrics_5, T_5 = validate_on_test_set(
            test_matrices, test_meta, test_authors,
            profiles, alpha0_dict, authors_5, weights, 
            output_suffix="_5author"
        )
        
        chunk_df_5, book_df_5 = run_madnun_attribution(
            "Madnun", profiles, alpha0_dict, authors_5, weights, T_opt=T_5, output_suffix="_5author"
        )
    
    # -------------------------------------------------------------------------
    # Step 7: Save all metrics
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SAVING FINAL METRICS")
    print("=" * 70)
    
    all_metrics = {
        'test6_6author': test_metrics_6,
    }
    if len(authors_5) < len(authors_list):
        all_metrics['test6_5author'] = test_metrics_5
    
    metrics_out = PIPELINE_OUTPUT / "test6_metrics.json"
    with open(metrics_out, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"✓ Saved test metrics: {metrics_out}")
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("MODULE 3 COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"\nOutputs saved to {PIPELINE_OUTPUT}/")
    print("  - madnun_chunk_posteriors.csv       (chunk-level posteriors, 6 authors)")
    print("  - madnun_book_results.csv           (book-level attribution, 6 authors)")
    print("  - madnun_chunk_posteriors_5author.csv (chunk-level, 5 authors)")
    print("  - madnun_book_results_5author.csv   (book-level, 5 authors)")
    print("  - test6_metrics.json                (MAP, log-loss, Brier)")
    print("  - view_weights.json                 (entropy-based view weights)")
    print("\nReady for Module 4: mixture_modeling.py (Ikhwan DP-GMM)")
    print("=" * 70)


if __name__ == "__main__":
    main()
