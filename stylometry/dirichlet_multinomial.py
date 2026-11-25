"""
Module 2: dirichlet_multinomial.py
===================================
Estimates stylistic rigidity (α₀) for each author and feature view using
Empirical Bayes (Type-II Maximum Likelihood). Constructs final Dirichlet
profiles for downstream attribution tasks.

Inputs (from feature_engineering.py):
    - pipeline_output/base_frequencies.pkl
    - pipeline_output/Train_6_V{1-7}_*.npz (sparse count matrices) (V = view)
    - pipeline_output/Train_6_authors.csv
    - pipeline_output/Test_6_V{1-7}_*.npz (for validation) (V = view)
    - pipeline_output/Test_6_authors.csv

Outputs:
    - pipeline_output/estimated_alpha0.pkl
    - pipeline_output/dirichlet_profiles.pkl
    - pipeline_output/validation_metrics.csv
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.sparse import load_npz, csr_matrix
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
import warnings
import time

warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
from config import PIPELINE_OUTPUT, CHUNK_WORDS
ALPHA0_BOUNDS = (10.0, 10000.0)  # Bounds for α₀ optimization
EPSILON = 1e-6  # Small constant to prevent zero α values
VIEW_NAMES = [
    "V1_char", "V2_stop", "V3_pos",
    "V4_stop_pos", "V5_stop_char", "V6_pos_char", "V7_all"
]

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def load_training_data():
    """Load all training matrices and metadata from Module 1 outputs."""
    print("Loading training data from Module 1 outputs...")
    
    # Load base frequencies
    base_freqs = joblib.load(PIPELINE_OUTPUT / "base_frequencies.pkl")
    
    # Load author labels
    authors = pd.read_csv(
        PIPELINE_OUTPUT / "Train_6_authors.csv",
        header=None, names=["author"]
    )["author"].values
    
    # Load sparse matrices for all 7 views
    train_matrices = {}
    for view in VIEW_NAMES:
        matrix_path = PIPELINE_OUTPUT / f"Train_6_{view}.npz"
        train_matrices[view] = load_npz(matrix_path)
        print(f"  Loaded {view}: shape {train_matrices[view].shape}")
    
    return base_freqs, authors, train_matrices


def load_test_data():
    """Load test matrices for validation."""
    print("\nLoading test data for validation...")
    
    authors = pd.read_csv(
        PIPELINE_OUTPUT / "Test_6_authors.csv",
        header=None, names=["author"]
    )["author"].values
    
    test_matrices = {}
    for view in VIEW_NAMES:
        matrix_path = PIPELINE_OUTPUT / f"Test_6_{view}.npz"
        test_matrices[view] = load_npz(matrix_path)
    
    return authors, test_matrices


# def compute_log_marginal_likelihood(alpha0, X_author, f):
#     """
#     Compute the negative log-marginal likelihood of the training data
#     given α₀ and base frequencies f.
    
#     This is the objective function for Empirical Bayes optimization.
    
#     Parameters:
#     -----------
#     alpha0 : float
#         Scalar concentration parameter to optimize
#     X_author : scipy.sparse.csr_matrix
#         Count matrix for a single author (shape: C × V)
#     f : numpy.ndarray
#         Base frequency vector (shape: V,), must sum to 1.0
    
#     Returns:
#     --------
#     float
#         Negative log-marginal likelihood (to minimize)
#     """
#     # Convert sparse matrix to dense for vectorized operations
#     # (This is acceptable since we're working with a single author's data)
#     X_dense = X_author.toarray().astype(np.float64)
    
#     # Calculate chunk lengths (total counts per chunk)
#     N = X_dense.sum(axis=1)  # shape: (C,)
    
#     # Compute log-marginal likelihood for all chunks
#     # Formula: log Γ(α₀) - log Γ(N + α₀) + Σᵢ [log Γ(xᵢ + α₀fᵢ) - log Γ(α₀fᵢ)]
    
#     # Term 1: log Γ(α₀) - log Γ(N + α₀) for each chunk
#     term1 = gammaln(alpha0) - gammaln(N + alpha0)  # shape: (C,)
    
#     # Term 2: Σᵢ [log Γ(xᵢ + α₀fᵢ) - log Γ(α₀fᵢ)] for each chunk
#     # This is the expensive part - we vectorize it completely
#     alpha_f = alpha0 * f  # shape: (V,)
    
#     # Compute log Γ(xᵢ + α₀fᵢ) for all features and chunks
#     # X_dense has shape (C, V), alpha_f has shape (V,)
#     # Broadcasting: X_dense + alpha_f has shape (C, V)
#     log_gamma_x_plus_alpha = gammaln(X_dense + alpha_f)  # shape: (C, V)
#     log_gamma_alpha = gammaln(alpha_f)  # shape: (V,)
    
#     # Sum over features for each chunk
#     term2 = np.sum(log_gamma_x_plus_alpha - log_gamma_alpha, axis=1)  # shape: (C,)
    
#     # Total log-likelihood (sum over all chunks)
#     log_likelihood = np.sum(term1 + term2)
    
#     # Return negative log-likelihood (for minimization)
#     return -log_likelihood

def compute_log_marginal_likelihood(alpha0, X_author, f, eps=0.0):
    """
    Numerically stable log-marginal likelihood using sparse operations.

    eps is added to every alpha_i = alpha0 * f_i. Estimation uses eps = 0 (every feature seen in
    an author's training chunks has f_i > 0). Validation on held-out chunks must use eps = EPSILON,
    the same smoothing as the final profiles (construct_dirichlet_profile, Module 3): otherwise a
    feature the author never used in training gives Gamma(0) = inf, and the whole author would get
    the 1e10 penalty below instead of a real score.
    """
    X_csr = X_author.tocsr()
    C, V = X_csr.shape
    
    # Chunk lengths
    N = np.asarray(X_csr.sum(axis=1)).flatten().astype(np.float64)
    
    # Term 1: log Γ(α₀) - log Γ(N + α₀) for each chunk
    term1 = gammaln(alpha0) - gammaln(N + alpha0)  # shape: (C,)
    
    # Term 2: Only compute for NON-ZERO entries (exploit sparsity)
    alpha_f = alpha0 * f + eps  # shape: (V,)
    log_gamma_alpha_f = gammaln(alpha_f)  # Precompute once
    
    term2 = np.zeros(C, dtype=np.float64)
    
    # Iterate over non-zero entries only
    for row_idx in range(C):
        start, end = X_csr.indptr[row_idx], X_csr.indptr[row_idx + 1]
        if start == end:
            continue  # Empty row
        
        col_indices = X_csr.indices[start:end]
        values = X_csr.data[start:end].astype(np.float64)
        
        # log Γ(xᵢ + α₀fᵢ) - log Γ(α₀fᵢ) for non-zero xᵢ only
        term2[row_idx] = np.sum(
            gammaln(values + alpha_f[col_indices]) - log_gamma_alpha_f[col_indices]
        )
    
    log_likelihood = np.sum(term1 + term2)
    
    # Guard against NaN
    if np.isnan(log_likelihood) or np.isinf(log_likelihood):
        return 1e10  # Return large positive value (bad solution)
    
    return -log_likelihood


def optimize_alpha0(X_author, f, view_name, author_name):
    """
    Find the optimal α₀ that maximizes the marginal likelihood.
    
    Parameters:
    -----------
    X_author : scipy.sparse.csr_matrix
        Training chunks for a single author
    f : numpy.ndarray
        Base frequency vector for this author/view
    view_name : str
        Name of the feature view (for logging)
    author_name : str
        Name of the author (for logging)
    
    Returns:
    --------
    float
        Optimal α₀ value
    """
    # Define objective function with fixed X and f
    def objective(alpha0):
        return compute_log_marginal_likelihood(alpha0, X_author, f)
    
    # Optimize using bounded scalar minimization
    result = minimize_scalar(
        objective,
        bounds=ALPHA0_BOUNDS,
        method='bounded'
    )
    
    if not result.success:
        warnings.warn(
            f"Optimization failed for {author_name} / {view_name}. "
            f"Using lower bound {ALPHA0_BOUNDS[0]}."
        )
        return ALPHA0_BOUNDS[0]
    
    return result.x


def construct_dirichlet_profile(alpha0, f):
    """
    Construct the final Dirichlet parameter vector α = α₀ · f + ε.
    
    Parameters:
    -----------
    alpha0 : float
        Estimated concentration parameter
    f : numpy.ndarray
        Base frequency vector (sums to 1.0)
    
    Returns:
    --------
    numpy.ndarray
        Dirichlet parameter vector α
    """
    alpha = alpha0 * f + EPSILON
    return alpha


def validate_on_test_set(alpha0_dict, base_freqs, test_matrices, test_authors):
    """
    Validate the estimated α₀ values on the held-out test set.
    Compare against a fixed α₀ = 100 baseline.
    
    Returns:
    --------
    pandas.DataFrame
        Validation metrics comparing fixed vs. estimated α₀
    """
    print("\nValidating on test set...")
    
    results = []
    
    for view in VIEW_NAMES:
        X_test = test_matrices[view]
        
        # Test with fixed α₀ = 100
        loglik_fixed = 0.0
        for author in base_freqs.keys():
            mask = test_authors == author
            if not np.any(mask):
                continue
            X_author_test = X_test[mask]
            f = base_freqs[author][view]
            alpha0_fixed = 100.0
            loglik_fixed += compute_log_marginal_likelihood(alpha0_fixed, X_author_test, f, eps=EPSILON)
        
        # Test with estimated α₀
        loglik_estimated = 0.0
        for author in base_freqs.keys():
            mask = test_authors == author
            if not np.any(mask):
                continue
            X_author_test = X_test[mask]
            f = base_freqs[author][view]
            alpha0_est = alpha0_dict[(author, view)]
            loglik_estimated += compute_log_marginal_likelihood(alpha0_est, X_author_test, f, eps=EPSILON)
        
        # Calculate improvement
        improvement = loglik_estimated - loglik_fixed
        
        results.append({
            'view': view,
            'loglik_fixed_alpha0_100': -loglik_fixed,
            'loglik_estimated_alpha0': -loglik_estimated,
            'improvement': improvement,
            'better': improvement < 0  # Lower negative log-likelihood is better
        })
    
    return pd.DataFrame(results)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    """Main pipeline for Experiment 1: Estimating Stylistic Rigidity."""
    
    start_time = time.time()
    print("=" * 70)
    print("MODULE 2: DIRICHLET-MULTINOMIAL EMPIRICAL BAYES")
    print("Estimating Stylistic Rigidity (α₀) for 6 Authors × 7 Views")
    print("=" * 70)
    
    # -------------------------------------------------------------------------
    # Step 1: Load data from Module 1
    # -------------------------------------------------------------------------
    base_freqs, train_authors, train_matrices = load_training_data()
    test_authors, test_matrices = load_test_data()
    
    unique_authors = sorted(list(set(train_authors)))
    print(f"\nAuthors: {unique_authors}")
    print(f"Views: {VIEW_NAMES}")
    print(f"Total optimizations: {len(unique_authors) * len(VIEW_NAMES)}")
    
    # -------------------------------------------------------------------------
    # Step 2: Estimate α₀ for each author and view
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("ESTIMATING α₀ VIA EMPIRICAL BAYES")
    print("=" * 70)
    
    alpha0_dict = {}
    dirichlet_profiles = {}
    
    total_combinations = len(unique_authors) * len(VIEW_NAMES)
    current = 0

    print("\n" + "=" * 70)
    print("AUTHOR CHUNK DISTRIBUTION")
    print("=" * 70)
    for author in unique_authors:
        n_chunks = (train_authors == author).sum()
        print(f"  {author}: {n_chunks} chunks")

    # Minimum training text for estimating alpha0, in WORDS (90,000 = 300 chunks of 300 words), so
    # that longer chunks (CHUNK_WORDS = 600, 900) do not push small authors onto the fallback.
    MIN_WORDS_FOR_ESTIMATION = 90_000
    MIN_CHUNKS_FOR_ESTIMATION = -(-MIN_WORDS_FOR_ESTIMATION // CHUNK_WORDS)   # ceil
    print(f"\n  alpha0 estimated for authors with >= {MIN_CHUNKS_FOR_ESTIMATION} training chunks "
          f"({MIN_WORDS_FOR_ESTIMATION:,} words at {CHUNK_WORDS} words per chunk); fallback 100 otherwise")
    for author in unique_authors:
        print(f"\n{'─' * 70}")
        print(f"Author: {author}")
        print(f"{'─' * 70}")
        
        # Extract this author's training chunks
        author_mask = train_authors == author
        X_author = train_matrices[VIEW_NAMES[0]][author_mask]  # Get shape reference


        n_chunks = author_mask.sum()
        dirichlet_profiles[author] = {}

        if n_chunks < MIN_CHUNKS_FOR_ESTIMATION:
            print(f"  WARNING: {author} has only {n_chunks} chunks. Using fallback α₀ = 100.0")
            for view in VIEW_NAMES:
                alpha0_dict[(author, view)] = 100.0
                f = base_freqs[author][view]
                dirichlet_profiles[author][view] = construct_dirichlet_profile(100.0, f)
            continue

        
        
        for view in VIEW_NAMES:
            current += 1
            print(f"\n[{current}/{total_combinations}] Processing {view}...")
            
            # Get this author's data for this view
            X_author_view = train_matrices[view][author_mask]
            f = base_freqs[author][view]
            
            # Verify base frequencies sum to 1.0
            if not np.isclose(f.sum(), 1.0, atol=1e-6):
                raise ValueError(
                    f"Base frequencies for {author}/{view} do not sum to 1.0! "
                    f"Sum = {f.sum()}"
                )
            
            # Optimize α₀
            start_opt = time.time()
            alpha0_opt = optimize_alpha0(X_author_view, f, view, author)
            opt_time = time.time() - start_opt
            
            print(f"  ✓ Optimal α₀ = {alpha0_opt:.2f} (optimized in {opt_time:.2f}s)")
            
            # Store results
            alpha0_dict[(author, view)] = alpha0_opt
            
            # Construct final Dirichlet profile
            alpha_profile = construct_dirichlet_profile(alpha0_opt, f)
            dirichlet_profiles[author][view] = alpha_profile
            
            print(f"  ✓ Dirichlet profile constructed (shape: {alpha_profile.shape})")
    
    # -------------------------------------------------------------------------
    # Step 3: Validate on test set
    # -------------------------------------------------------------------------
    validation_df = validate_on_test_set(
        alpha0_dict, base_freqs, test_matrices, test_authors
    )
    
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)
    print(validation_df.to_string(index=False))
    
    # Count how many views improved
    n_improved = validation_df['better'].sum()
    print(f"\n✓ Empirical Bayes improved log-likelihood in {n_improved}/{len(VIEW_NAMES)} views")
    
    # -------------------------------------------------------------------------
    # Step 4: Save outputs
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SAVING OUTPUTS")
    print("=" * 70)
    
    # Save estimated α₀ values
    joblib.dump(alpha0_dict, PIPELINE_OUTPUT / "estimated_alpha0.pkl")
    print(f"✓ Saved estimated_alpha0.pkl")
    
    # Save Dirichlet profiles
    joblib.dump(dirichlet_profiles, PIPELINE_OUTPUT / "dirichlet_profiles.pkl")
    print(f"✓ Saved dirichlet_profiles.pkl")
    
    # Save validation metrics
    validation_df.to_csv(PIPELINE_OUTPUT / "validation_metrics.csv", index=False)
    print(f"✓ Saved validation_metrics.csv")
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("MODULE 2 COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"\nOutputs saved to {PIPELINE_OUTPUT}/")
    print(f"  - estimated_alpha0.pkl (α₀ values for Table 1)")
    print(f"  - dirichlet_profiles.pkl (α vectors for Module 3)")
    print(f"  - validation_metrics.csv (Empirical Bayes vs fixed α₀)")
    print("\nReady for Module 3: attribution_engine.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
