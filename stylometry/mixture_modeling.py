"""
Module 4: mixture_modeling.py
==============================
Unsupervised Dirichlet Process Gaussian Mixture Modeling for the
Ikhwan al-Safa corpus. Detects latent sub-authorial clusters and
provides quantitative evidence for the multi-author hypothesis of
the Rasa'il Ikhwan al-Safa.

This module implements Experiment 3 of the JCLS paper:
  1. TF-IDF + L2 normalization of the combined Ikhwan feature matrix
  2. UMAP embedding (30D for clustering, 2D for visualization)
  3. Variational Dirichlet Process GMM (BayesianGaussianMixture)
  4. Effective cluster count K_eff via weight perplexity
  5. Control experiments on single authors (null distribution)
  6. Inverse mapping: stylistic residuals R_k per cluster
  7. Cross-tabulation with Rasa'il disciplinary divisions

    Note:
    files were categorized by extracted features: 
        char n-grams, stopword n-grams, pos n-grams, 
        pairs of each, 
        and all 3 together
        Names follow this convention:
        ["V1_char", "V2_stop", "V3_pos",
        "V4_stop_pos", "V5_stop_char", "V6_pos_char", "V7_all"]

Inputs (from Module 1):
  - pipeline_output/Ikhwan_All_V7_all.npz (combined sparse counts) 
  - pipeline_output/Ikhwan_All_metadata.csv
  - pipeline_output/Ikhwan_All_authors.csv
  - pipeline_output/Train_6_V7_all.npz + Test_6_V7_all.npz (for controls)
  - pipeline_output/Train_6_metadata.csv + Test_6_metadata.csv
  - pipeline_output/vocab_stop.pkl, vocab_pos.pkl, vocab_char.pkl

Outputs:
  - pipeline_output/ikhwan_cluster_assignments.csv
  - pipeline_output/ikhwan_k_eff_results.json
  - pipeline_output/ikhwan_cluster_signatures.csv
  - pipeline_output/ikhwan_discipline_crosswalk.csv
  - pipeline_output/umap_2d_embeddings.csv
  - pipeline_output/control_experiment_results.json
  - pipeline_output/umap_reducer_30d.joblib
  - pipeline_output/umap_reducer_2d.joblib
"""

import numpy as np
import pandas as pd
import joblib
import json
import time
import warnings
from pathlib import Path
from collections import defaultdict

from scipy.sparse import load_npz, hstack, vstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from sklearn.mixture import BayesianGaussianMixture
import umap
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
from config import PIPELINE_OUTPUT, TREATISE_INPUT

# PCA hyperparameters (denoising step before UMAP)
PCA_N_COMPONENTS = 30 #12 #50 #20

# UMAP hyperparameters
UMAP_N_COMPONENTS = 30 #10 15 30        # For clustering (dense manifold)
UMAP_N_NEIGHBORS = 15 #30 #15 50         # Local vs global structure balance
UMAP_MIN_DIST = 0.1 #0.3
UMAP_METRIC = 'cosine'        # Appropriate for L2-normalized TF-IDF
UMAP_RANDOM_STATE = 42

# DP-GMM hyperparameters
DPGMM_N_COMPONENTS = 50       # Artificially high; DP shrinks unused weights
# DPGMM_COVARIANCE_TYPE = 'full'
DPGMM_COVARIANCE_TYPE = 'diag'
DPGMM_WEIGHT_CONCENTRATION = 5.0  # gamma parameter; tune via sensitivity    (0.1, 0.5, 1.0, 5.0)
DPGMM_MAX_ITER = 500 #50                                                   (lowered for tuning)
DPGMM_TOL = 1e-3
DPGMM_RANDOM_STATE = 42

# Minimum cluster weight to consider "active" for literary interpretation
MIN_CLUSTER_WEIGHT = 0.05

# Number of top features to extract per cluster signature
TOP_N_FEATURES = 20

# Bootstrap iterations for single-author null distribution
N_BOOTSTRAP = 50
BOOTSTRAP_RANDOM_SEED = 42

# Canonical single authors for control experiments
CONTROL_AUTHORS = [
    "AbuNasrFarabi",
    "IbnCarabi",
    "IbnWalidTurtushi",
    "AbuTalibMakki",
    "IbnCarabiIshbili",
    "IbnYusufJuwayni",
    "FakhrDinRazi",
    "IbnHawazinQushayri",
    "Ghazali",
    "IbnSina"
]

# Book folder that treatise_input/ikhwan_chunk_treatise_map.csv refers to
RASAIL_BOOK = "IkhwanSafa.Rasail"

# Rasa'il Ikhwan al-Safa disciplinary mapping
# Adjust these ranges if your treatise numbering differs
DISCIPLINE_MAP = {
    'Mathematics': range(1, 14),       # Treatises 1-13
    'Natural Sciences': range(14, 30), # Treatises 14-29
    'Psychology/Intellect': range(30, 42), # Treatises 30-41
    'Theology': range(42, 53)          # Treatises 42-52
}

# View boundaries in V7_all (matches Module 1's hstack order)
# V7_all = hstack([X_stop, X_pos, X_char])
VIEW_BOUNDARIES = {
    'stop': (0, 500),
    'pos': (500, 1000),
    'char': (1000, 3000)
}


# ==============================================================================
# DATA LOADING
# ==============================================================================
def load_ikhwan_data():
    """Load the full Ikhwan al-Safa corpus and metadata."""
    print("Loading Ikhwan al-Safa corpus...")
    
    X_sparse = load_npz(PIPELINE_OUTPUT / "Ikhwan_All_V7_all.npz")
    metadata = pd.read_csv(PIPELINE_OUTPUT / "Ikhwan_All_metadata.csv")
    
    print(f"  Loaded {X_sparse.shape[0]} chunks × {X_sparse.shape[1]} features")
    return X_sparse, metadata


def load_single_author_data(author_name):
    """Load all chunks (Train+Test) for a single control author."""
    print(f"  Loading {author_name}...")
    
    # Load Train_6 and Test_6 matrices
    train_path = PIPELINE_OUTPUT / f"Train_6_V7_all.npz"
    test_path = PIPELINE_OUTPUT / f"Test_6_V7_all.npz"
    
    X_train = load_npz(train_path)
    X_test = load_npz(test_path)
    
    # Load metadata
    train_meta = pd.read_csv(PIPELINE_OUTPUT / "Train_6_metadata.csv")
    test_meta = pd.read_csv(PIPELINE_OUTPUT / "Test_6_metadata.csv")
    
    train_authors = pd.read_csv(
        PIPELINE_OUTPUT / "Train_6_authors.csv",
        header=None, names=["author"]
    )["author"].values
    
    test_authors = pd.read_csv(
        PIPELINE_OUTPUT / "Test_6_authors.csv",
        header=None, names=["author"]
    )["author"].values
    
    # Filter to this author
    train_mask = train_authors == author_name
    test_mask = test_authors == author_name
    
    parts = [X_train[train_mask], X_test[test_mask]]
    # Book-level split also holds out a calibration split; include it so controls use all chunks
    if (PIPELINE_OUTPUT / "Cal_6_V7_all.npz").exists():
        cal_authors = pd.read_csv(PIPELINE_OUTPUT / "Cal_6_authors.csv", header=None,
                                  names=["author"])["author"].values
        parts.append(load_npz(PIPELINE_OUTPUT / "Cal_6_V7_all.npz")[cal_authors == author_name])
    X_author = vstack(parts)

    print(f"    {X_author.shape[0]} chunks")
    return X_author


def load_vocabularies():
    """Load and invert the locked vocabularies from Module 1."""
    print("Loading vocabularies...")
    
    vocab_stop = joblib.load(PIPELINE_OUTPUT / "vocab_stop.pkl")
    vocab_pos = joblib.load(PIPELINE_OUTPUT / "vocab_pos.pkl")
    vocab_char = joblib.load(PIPELINE_OUTPUT / "vocab_char.pkl")
    
    # Invert: feature_name -> index becomes index -> feature_name
    def invert_vocab(vocab_dict):
        return {idx: feat for feat, idx in vocab_dict.items()}
    
    inv_stop = invert_vocab(vocab_stop)
    inv_pos = invert_vocab(vocab_pos)
    inv_char = invert_vocab(vocab_char)
    
    # Reconstruct combined vocabulary in V7_all order: stop + pos + char
    combined_vocab = {}
    for idx, feat in inv_stop.items():
        combined_vocab[idx] = (feat, 'stop')
    for idx, feat in inv_pos.items():
        combined_vocab[idx + len(inv_stop)] = (feat, 'pos')
    for idx, feat in inv_char.items():
        combined_vocab[idx + len(inv_stop) + len(inv_pos)] = (feat, 'char')
    
    print(f"  Combined vocab size: {len(combined_vocab)}")
    return combined_vocab


def extract_treatise_info(metadata):
    """
    Extract treatise number, role, and discipline from the explicit 
    chunk-to-treatise mapping CSV.
    """
    print("Loading explicit treatise mapping...")
    mapping_path = TREATISE_INPUT / "ikhwan_chunk_treatise_map.csv"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Missing treatise mapping: {mapping_path}")
    
    treatise_map = pd.read_csv(mapping_path)

    # The map covers only the Rasa'il. chunk_ids restart at chunk_0001 in every book,
    # so merge on (book, chunk_id); other Ikhwan books stay unmapped.
    treatise_map['book'] = RASAIL_BOOK
    metadata = metadata.merge(treatise_map, on=['book', 'chunk_id'], how='left')
    
    # Handle missing treatise numbers (e.g., 'pre_first' chunks before Treatise 1)
    metadata['treatise_num'] = metadata['treatise_num'].fillna(0).astype(int)
    
    # Map treatise numbers to the 4 historical disciplines
    def get_discipline(t_num):
        if t_num == 0:
            return 'Pre-First / Unknown'
        for disc_name, treatise_range in DISCIPLINE_MAP.items():
            if t_num in treatise_range:
                return disc_name
        return 'Unknown'
        
    metadata['discipline'] = metadata['treatise_num'].apply(get_discipline)
    metadata.loc[metadata['book'] != RASAIL_BOOK, 'discipline'] = 'Other Ikhwan work'

    # Rename for consistency with downstream code (crosswalk, etc.)
    metadata.rename(columns={'treatise_num': 'treatise'}, inplace=True)
    
    # Fill missing roles just in case
    metadata['role'] = metadata['role'].fillna('unknown')
    
    print(f"  Successfully mapped {len(metadata)} chunks.")
    print(f"  Treatises found: {metadata['treatise'].nunique()}")
    print(f"  Discipline distribution:\n{metadata['discipline'].value_counts().to_string()}")
    
    return metadata


# ==============================================================================
# FEATURE TRANSFORMATION
# ==============================================================================
def transform_to_tfidf(X_sparse):
    """
    Convert sparse count matrix to TF-IDF, then L2-normalize.
    This prepares the data for UMAP + Gaussian mixture modeling.
    """
    print("Applying TF-IDF transformation...")
    
    tfidf = TfidfTransformer(sublinear_tf=True)  # sublinear_tf dampens very frequent features
    X_tfidf = tfidf.fit_transform(X_sparse)
    
    print("  L2-normalizing rows...")
    X_normalized = normalize(X_tfidf, norm='l2', axis=1)
    
    # Convert to dense for UMAP
    X_dense = X_normalized.toarray().astype(np.float32)
    
    print(f"  Output shape: {X_dense.shape}")
    return X_dense, tfidf


# ==============================================================================
# UMAP EMBEDDING
# ==============================================================================
def fit_umap(X_dense, n_components, random_state=UMAP_RANDOM_STATE):
    """Fit UMAP reducer and return embeddings."""
    print(f"Fitting UMAP (n_components={n_components})...")
    
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=random_state,
        n_jobs=-1
    )
    
    Z = reducer.fit_transform(X_dense)
    print(f"  Output shape: {Z.shape}")
    return Z, reducer


# ==============================================================================
# DP-GMM FITTING
# ==============================================================================
def fit_dpgmm(Z, weight_concentration=DPGMM_WEIGHT_CONCENTRATION):
    """
    Fit a Dirichlet Process Gaussian Mixture Model.
    Returns the fitted model and cluster assignments.
    """
    print(f"Fitting DP-GMM (gamma={weight_concentration})...")
    
    model = BayesianGaussianMixture(
        weight_concentration_prior_type='dirichlet_process',
        n_components=DPGMM_N_COMPONENTS,
        covariance_type=DPGMM_COVARIANCE_TYPE,
        weight_concentration_prior=weight_concentration,
        max_iter=DPGMM_MAX_ITER,
        tol=DPGMM_TOL,
        random_state=DPGMM_RANDOM_STATE,
        verbose=0
    )
    
    model.fit(Z)
    assignments = model.predict(Z)
    probabilities = model.predict_proba(Z)
    
    print(f"  Converged in {model.n_iter_} iterations")
    print(f"  Active clusters (weight > {MIN_CLUSTER_WEIGHT}): "
          f"{np.sum(model.weights_ > MIN_CLUSTER_WEIGHT)}")
    
    return model, assignments, probabilities


def compute_k_eff(weights):
    """
    Compute the effective number of clusters as the perplexity
    of the mixture weight distribution.
    
    K_eff = exp(-sum(pi_k * log(pi_k)))
    
    This is a continuous, differentiable measure of fragmentation.
    """
    # Filter out near-zero weights to avoid log(0)
    active_weights = weights[weights > 1e-10]
    active_weights = active_weights / active_weights.sum()  # Re-normalize
    
    entropy = -np.sum(active_weights * np.log(active_weights))
    k_eff = np.exp(entropy)
    
    return k_eff


# ==============================================================================
# CONTROL EXPERIMENTS
# ==============================================================================
# def run_control_experiment(author_name, X_dense_full, tfidf):
#     """
#     Run the full UMAP + DP-GMM pipeline on a single author.
#     Returns K_eff for that author.
#     """
#     print(f"\n  Control: {author_name}")
    
#     # Transform
#     X_tfidf = tfidf.transform(X_dense_full)
#     X_normalized = normalize(X_tfidf, norm='l2', axis=1)
#     X_dense = X_normalized.toarray().astype(np.float32)
    
#     # UMAP
#     Z, _ = fit_umap(X_dense, UMAP_N_COMPONENTS, random_state=UMAP_RANDOM_STATE)
    
#     # DP-GMM
#     model, _, _ = fit_dpgmm(Z, weight_concentration=DPGMM_WEIGHT_CONCENTRATION)
    
#     k_eff = compute_k_eff(model.weights_)
#     n_active = np.sum(model.weights_ > MIN_CLUSTER_WEIGHT)
    
#     print(f"    K_eff = {k_eff:.3f}, active clusters = {n_active}")
#     return k_eff, n_active, model.weights_

# def run_control_experiment(author_name, X_author_sparse, tfidf, pca):
#     """
#     Run the full PCA → UMAP → DP-GMM pipeline on a single author.
#     Returns K_eff for that author.
#     """
#     print(f"\n  Control: {author_name}")
    
#     # Transform
#     X_tfidf = tfidf.transform(X_author_sparse)
#     X_normalized = normalize(X_tfidf, norm='l2', axis=1)
#     X_dense = X_normalized.toarray().astype(np.float32)
    
#     # PCA (use the SAME fitted PCA from Ikhwan — critical for comparability)
#     X_pca = pca.transform(X_dense)
    
#     # UMAP (fit fresh — each author gets their own manifold)
#     Z, _ = fit_umap(X_pca, UMAP_N_COMPONENTS, random_state=UMAP_RANDOM_STATE)
    
#     # DP-GMM
#     model, _, _ = fit_dpgmm(Z, weight_concentration=DPGMM_WEIGHT_CONCENTRATION)
    
#     k_eff = compute_k_eff(model.weights_)
#     n_active = np.sum(model.weights_ > MIN_CLUSTER_WEIGHT)
    
#     print(f"    K_eff = {k_eff:.3f}, active clusters = {n_active}")
#     return k_eff, n_active, model.weights_

# def run_control_experiment(author_name, X_author_sparse, tfidf, pca):
#     """Run the full PCA + DP-GMM pipeline on a single author."""
#     print(f"\n  Control: {author_name}")
    
#     # Transform
#     X_tfidf = tfidf.transform(X_author_sparse)
#     X_normalized = normalize(X_tfidf, norm='l2', axis=1)
#     X_dense = X_normalized.toarray().astype(np.float32)
    
#     # PCA using the FITTED transformer from Ikhwan (critical for fair comparison)
#     X_pca = pca.transform(X_dense)
    
#     # DP-GMM
#     model, _, _ = fit_dpgmm(X_pca, weight_concentration=DPGMM_WEIGHT_CONCENTRATION)
    
#     k_eff = compute_k_eff(model.weights_)
#     n_active = np.sum(model.weights_ > MIN_CLUSTER_WEIGHT)
    
#     print(f"    K_eff = {k_eff:.3f}, active clusters = {n_active}")
#     return k_eff, n_active, model.weights_

def run_control_experiment(author_name, X_author_sparse, tfidf, pca, 
                           target_size=1894):  # Match Ikhwan size
    """Run the full PCA + DP-GMM pipeline on a single author."""
    print(f"\n  Control: {author_name}")
    
    # Transform
    X_tfidf = tfidf.transform(X_author_sparse)
    X_normalized = normalize(X_tfidf, norm='l2', axis=1)
    X_dense = X_normalized.toarray().astype(np.float32)
    
    # SUBSAMPLE to match Ikhwan size (critical for fair comparison)
    if X_dense.shape[0] > target_size:
        rng = np.random.RandomState(42)
        indices = rng.choice(X_dense.shape[0], size=target_size, replace=False)
        X_dense = X_dense[indices]
        print(f"    Subsampled to {target_size} chunks for fair comparison")
    
    # PCA using the FITTED transformer from Ikhwan
    X_pca = pca.transform(X_dense)
    
    # DP-GMM
    model, _, _ = fit_dpgmm(X_pca, weight_concentration=DPGMM_WEIGHT_CONCENTRATION)
    
    k_eff = compute_k_eff(model.weights_)
    n_active = np.sum(model.weights_ > MIN_CLUSTER_WEIGHT)
    
    print(f"    K_eff = {k_eff:.3f}, active clusters = {n_active}")
    return k_eff, n_active, model.weights_

def bootstrap_single_author_k_eff(author_name, X_author_sparse, tfidf,
                                   n_bootstrap=N_BOOTSTRAP):
    """
    Bootstrap null distribution for a single author's K_eff.
    Subsamples to match Ikhwan corpus size.
    """
    print(f"  Bootstrapping {author_name} ({n_bootstrap} iterations)...")
    
    # Transform the full author corpus
    X_tfidf = tfidf.transform(X_author_sparse)
    X_normalized = normalize(X_tfidf, norm='l2', axis=1)
    X_dense = X_normalized.toarray().astype(np.float32)
    
    n_ikhwan = X_dense.shape[0]  # Target sample size
    n_author = X_dense.shape[0]
    
    # If author has fewer chunks than Ikhwan, use all of them
    sample_size = min(n_ikhwan, n_author)
    
    k_effs = []
    rng = np.random.RandomState(BOOTSTRAP_RANDOM_SEED)
    
    for i in range(n_bootstrap):
        # Subsample
        indices = rng.choice(n_author, size=sample_size, replace=(sample_size > n_author))
        X_sample = X_dense[indices]
        
        # UMAP (with different random state each iteration)
        reducer = umap.UMAP(
            n_components=UMAP_N_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=i,
            n_jobs=-1
        )
        Z_sample = reducer.fit_transform(X_sample)
        
        # DP-GMM
        model = BayesianGaussianMixture(
            weight_concentration_prior_type='dirichlet_process',
            n_components=DPGMM_N_COMPONENTS,
            covariance_type=DPGMM_COVARIANCE_TYPE,
            weight_concentration_prior=DPGMM_WEIGHT_CONCENTRATION,
            max_iter=DPGMM_MAX_ITER,
            tol=DPGMM_TOL,
            random_state=i,
            verbose=0
        )
        model.fit(Z_sample)
        
        k_eff = compute_k_eff(model.weights_)
        k_effs.append(k_eff)
    
    k_effs = np.array(k_effs)
    mean_k = k_effs.mean()
    ci_lower = np.percentile(k_effs, 2.5)
    ci_upper = np.percentile(k_effs, 97.5)
    
    print(f"    Mean K_eff = {mean_k:.3f}, 95% CI = [{ci_lower:.3f}, {ci_upper:.3f}]")
    return mean_k, ci_lower, ci_upper


# ==============================================================================
# INVERSE MAPPING: STYLISTIC RESIDUALS
# ==============================================================================
def compute_cluster_signatures(X_dense, assignments, combined_vocab,
                                top_n=TOP_N_FEATURES):
    """
    For each cluster, compute the stylistic residual vector:
    R_k = x̄_k - x̄_global
    
    Returns a DataFrame with top features per cluster.
    """
    print("Computing cluster signatures (stylistic residuals)...")
    
    # Global mean
    x_global = X_dense.mean(axis=0)
    
    # Get unique active clusters
    unique_clusters = np.unique(assignments)
    
    signatures = []
    
    for k in unique_clusters:
        mask = assignments == k
        n_chunks = mask.sum()
        
        # Cluster mean in original feature space
        x_k = X_dense[mask].mean(axis=0)
        
        # Residual vector
        R_k = x_k - x_global
        
        # Get top positive residuals (features more frequent in this cluster)
        top_indices = np.argsort(R_k)[::-1][:top_n]
        
        for rank, idx in enumerate(top_indices, 1):
            if idx in combined_vocab:
                feature_name, feature_type = combined_vocab[idx]
                residual_weight = R_k[idx]
                
                signatures.append({
                    'cluster_id': int(k),
                    'cluster_size': int(n_chunks),
                    'rank': rank,
                    'feature_name': feature_name,
                    'feature_type': feature_type,
                    'residual_weight': float(residual_weight)
                })
    
    return pd.DataFrame(signatures)


# ==============================================================================
# DISCIPLINE CROSSWALK
# ==============================================================================
def compute_discipline_crosswalk(metadata, assignments, model_weights):
    """
    Cross-tabulate cluster assignments with Rasa'il disciplinary divisions.
    Computes cluster purity and discipline distribution per cluster.
    """
    print("Computing discipline crosswalk...")
    
    metadata = metadata.copy()
    metadata['cluster_id'] = assignments
    
    # Filter to active clusters
    active_clusters = np.where(model_weights > MIN_CLUSTER_WEIGHT)[0]
    
    crosswalk_rows = []
    
    for k in active_clusters:
        cluster_mask = metadata['cluster_id'] == k
        cluster_data = metadata[cluster_mask]
        n_total = len(cluster_data)
        
        # Discipline distribution
        discipline_counts = cluster_data['discipline'].value_counts()
        
        # Dominant discipline and purity
        if len(discipline_counts) > 0:
            dominant_disc = discipline_counts.index[0]
            dominant_count = discipline_counts.iloc[0]
            purity = dominant_count / n_total
        else:
            dominant_disc = 'Unknown'
            purity = 0.0
        
        row = {
            'cluster_id': int(k),
            'cluster_weight': float(model_weights[k]),
            'n_chunks': int(n_total),
            'dominant_discipline': dominant_disc,
            'purity': float(purity),
            'weight': float(model_weights[k])
        }
        
        # Add counts for each discipline
        for disc in DISCIPLINE_MAP.keys():
            row[f'n_{disc}'] = int(discipline_counts.get(disc, 0))
            row[f'pct_{disc}'] = float(discipline_counts.get(disc, 0) / n_total)
        
        crosswalk_rows.append(row)
    
    return pd.DataFrame(crosswalk_rows)


# ==============================================================================
# SENSITIVITY ANALYSIS
# ==============================================================================
def gamma_sensitivity_analysis(X_dense, gamma_values=[0.01, 0.1, 1.0, 10.0]):
    """
    Run DP-GMM with different gamma values to show robustness of K_eff.
    """
    print("\nGamma sensitivity analysis...")
    
    results = []
    
    for gamma in gamma_values:
        print(f"  gamma = {gamma}")
        model, _, _ = fit_dpgmm(X_dense, weight_concentration=gamma)
        k_eff = compute_k_eff(model.weights_)
        n_active = np.sum(model.weights_ > MIN_CLUSTER_WEIGHT)
        
        results.append({
            'gamma': gamma,
            'k_eff': float(k_eff),
            'n_active_clusters': int(n_active)
        })
    
    return pd.DataFrame(results)


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    """Main pipeline for Experiment 3: Ikhwan al-Safa DP-GMM analysis."""
    start_time = time.time()
    
    print("=" * 70)
    print("MODULE 4: MIXTURE MODELING")
    print("Ikhwan al-Safa Dirichlet Process GMM Analysis")
    print("=" * 70)
    
    # ==========================================================================
    # Step 1: Load data
    # ==========================================================================
    X_ikhwan_sparse, metadata = load_ikhwan_data()
    combined_vocab = load_vocabularies()
    
    # Extract treatise/discipline info
    metadata = extract_treatise_info(metadata)
    
    # ==========================================================================
    # Step 2: Feature transformation (TF-IDF + L2 norm)
    # ==========================================================================
    print("\n" + "=" * 70)
    print("FEATURE TRANSFORMATION")
    print("=" * 70)
    
    X_ikhwan_dense, tfidf = transform_to_tfidf(X_ikhwan_sparse)
    
    # # ==========================================================================
    # # Step 3: UMAP embedding (30D for clustering, 2D for viz)
    # # ==========================================================================
    # print("\n" + "=" * 70)
    # print("UMAP EMBEDDING")
    # print("=" * 70)
    
    # Z_30d, reducer_30d = fit_umap(X_ikhwan_dense, n_components=UMAP_N_COMPONENTS)
    # Z_2d, reducer_2d = fit_umap(X_ikhwan_dense, n_components=2)
    
    # # Save reducers for reproducibility
    # joblib.dump(reducer_30d, PIPELINE_OUTPUT / "umap_reducer_30d.joblib")
    # joblib.dump(reducer_2d, PIPELINE_OUTPUT / "umap_reducer_2d.joblib")
    # print("✓ Saved UMAP reducers")

    # # ==========================================================================
    # # Step 3: PCA → UMAP embedding (PCA denoises, UMAP preserves local structure)
    # # ==========================================================================
    # print("\n" + "=" * 70)
    # print("PCA + UMAP EMBEDDING")
    # print("=" * 70)
    
    # # Step 3a: PCA denoising (reduces 3000D → 50D, removes sparse noise)
    # print(f"Fitting PCA (n_components={PCA_N_COMPONENTS})...")
    # pca = PCA(n_components=PCA_N_COMPONENTS, random_state=UMAP_RANDOM_STATE)
    # X_ikhwan_pca = pca.fit_transform(X_ikhwan_dense)
    # explained_var = pca.explained_variance_ratio_.sum()
    # print(f"  Output shape: {X_ikhwan_pca.shape}")
    # print(f"  Explained variance: {explained_var:.3f} ({explained_var*100:.1f}%)")
    
    # # Save PCA reducer for reproducibility
    # joblib.dump(pca, PIPELINE_OUTPUT / "pca_reducer.joblib")
    # print("✓ Saved pca_reducer.joblib")
    
    # # Step 3b: UMAP for clustering (10D, Euclidean metric — PCA space is Euclidean)
    # print(f"Fitting UMAP for clustering (n_components={UMAP_N_COMPONENTS})...")
    # reducer_cluster = umap.UMAP(
    #     n_components=UMAP_N_COMPONENTS,
    #     n_neighbors=UMAP_N_NEIGHBORS,
    #     min_dist=UMAP_MIN_DIST,
    #     metric='euclidean',       # Critical: PCA output lives in Euclidean space
    #     random_state=UMAP_RANDOM_STATE,
    #     n_jobs=-1
    # )
    # Z_cluster = reducer_cluster.fit_transform(X_ikhwan_pca)
    # print(f"  Output shape: {Z_cluster.shape}")
    
    # # Step 3c: UMAP for visualization (2D)
    # print("Fitting UMAP for visualization (n_components=2)...")
    # reducer_2d = umap.UMAP(
    #     n_components=2,
    #     n_neighbors=UMAP_N_NEIGHBORS,
    #     min_dist=UMAP_MIN_DIST,
    #     metric='euclidean',
    #     random_state=UMAP_RANDOM_STATE,
    #     n_jobs=-1
    # )
    # Z_2d = reducer_2d.fit_transform(X_ikhwan_pca)
    # print(f"  Output shape: {Z_2d.shape}")
    
    # # Save reducers for reproducibility
    # joblib.dump(reducer_cluster, PIPELINE_OUTPUT / "umap_reducer_cluster.joblib")
    # joblib.dump(reducer_2d, PIPELINE_OUTPUT / "umap_reducer_2d.joblib")
    # print("✓ Saved UMAP reducers")

    # ==========================================================================
    # Step 3: PCA for Clustering, UMAP for Visualization ONLY
    # ==========================================================================
    print("\n" + "=" * 70)
    print("PCA + UMAP EMBEDDING")
    print("=" * 70)
    
    # 3a: PCA for the GMM (preserves global variance, GMM-friendly)
    print(f"Fitting PCA for clustering (n_components={PCA_N_COMPONENTS})...")
    pca_cluster = PCA(n_components=PCA_N_COMPONENTS, random_state=UMAP_RANDOM_STATE)
    Z_cluster = pca_cluster.fit_transform(X_ikhwan_dense)
    print(f"  Output shape: {Z_cluster.shape}")
    joblib.dump(pca_cluster, PIPELINE_OUTPUT / "pca_cluster_reducer.joblib")
    
    # 3b: UMAP strictly for 2D visualization
    print("Fitting UMAP for visualization (n_components=2)...")
    reducer_2d = umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1, 
        metric='euclidean', random_state=UMAP_RANDOM_STATE, n_jobs=-1
    )
    Z_2d = reducer_2d.fit_transform(X_ikhwan_dense) # Fit on dense TF-IDF directly
    print(f"  Output shape: {Z_2d.shape}")
    joblib.dump(reducer_2d, PIPELINE_OUTPUT / "umap_reducer_2d.joblib")
    
    # ==========================================================================
    # Step 4: DP-GMM fitting
    # ==========================================================================
    print("\n" + "=" * 70)
    print("DIRICHLET PROCESS GMM")
    print("=" * 70)
    
    model, assignments, probabilities = fit_dpgmm(Z_cluster)   # was Z_30d
    k_eff_ikhwan = compute_k_eff(model.weights_)
    
    print(f"\n✓ Ikhwan al-Safa K_eff = {k_eff_ikhwan:.3f}")

    # Attach cluster assignments to the master metadata DataFrame 
    # so downstream steps (like the Boundary Test) can access them.
    metadata['cluster_id'] = assignments
    metadata['cluster_probability'] = probabilities.max(axis=1)

        # ==========================================================================
        # Step 4b: Save 2D embeddings for visualization (NOW THAT ASSIGNMENTS EXIST)
        # ==========================================================================
    umap_2d_df = pd.DataFrame({
        'chunk_id': metadata['chunk_id'].values,
        'book': metadata['book'].values,
        'treatise': metadata['treatise'].values,
        'discipline': metadata['discipline'].values,
        'role': metadata['role'].values,       
        'cluster_id': assignments,
        'cluster_probability': probabilities.max(axis=1),
        'umap_x': Z_2d[:, 0],
        'umap_y': Z_2d[:, 1]
    })
    umap_2d_df.to_csv(PIPELINE_OUTPUT / "umap_2d_embeddings.csv", index=False)
    print("✓ Saved umap_2d_embeddings.csv")
    # ==========================================================================
    # Step 5: Gamma sensitivity analysis
    # ==========================================================================
    print("\n" + "=" * 70)
    print("GAMMA SENSITIVITY ANALYSIS")
    print("=" * 70)
    
    sensitivity_df = gamma_sensitivity_analysis(Z_cluster)     # was Z_30d
    print(sensitivity_df.to_string(index=False))
    
    # ==========================================================================
    # Step 6: Control experiments (single authors)
    # ==========================================================================
    print("\n" + "=" * 70)
    print("CONTROL EXPERIMENTS: SINGLE AUTHORS")
    print("=" * 70)
    
    control_results = {}
    
    for author in CONTROL_AUTHORS:
        try:
            X_author_sparse = load_single_author_data(author)
            
            # Quick K_eff (no bootstrap for speed)
            # k_eff, n_active, weights = run_control_experiment(
            #     author, X_author_sparse, tfidf
            # )
            k_eff, n_active, weights = run_control_experiment(
                author, X_author_sparse, tfidf, pca_cluster   # added pca argument
            )
            
            control_results[author] = {
                'k_eff': float(k_eff),
                'n_active_clusters': int(n_active)
            }
            
            # Bootstrap CI (optional, comment out if too slow)
            # mean_k, ci_lower, ci_upper = bootstrap_single_author_k_eff(
            #     author, X_author_sparse, tfidf, n_bootstrap=20
            # )
            # control_results[author]['bootstrap_mean'] = float(mean_k)
            # control_results[author]['bootstrap_ci_lower'] = float(ci_lower)
            # control_results[author]['bootstrap_ci_upper'] = float(ci_upper)
            
        except Exception as e:
            print(f"  WARNING: Control experiment failed for {author}: {e}")
            control_results[author] = {'k_eff': None, 'error': str(e)}
    
    # ==========================================================================
    # Step 7: Inverse mapping (cluster signatures)
    # ==========================================================================
    print("\n" + "=" * 70)
    print("INVERSE MAPPING: CLUSTER SIGNATURES")
    print("=" * 70)
    
    signatures_df = compute_cluster_signatures(
        X_ikhwan_dense, assignments, combined_vocab, top_n=TOP_N_FEATURES
    )
    
    signatures_df.to_csv(PIPELINE_OUTPUT / "ikhwan_cluster_signatures.csv", index=False)
    print(f"✓ Saved ikhwan_cluster_signatures.csv ({len(signatures_df)} rows)")
    
    # Print top 5 features per active cluster
    active_clusters = np.where(model.weights_ > MIN_CLUSTER_WEIGHT)[0]
    for k in active_clusters:
        print(f"\n  Cluster {k} (n={np.sum(assignments == k)}, "
              f"weight={model.weights_[k]:.3f}):")
        cluster_sigs = signatures_df[signatures_df['cluster_id'] == k].head(5)
        for _, row in cluster_sigs.iterrows():
            print(f"    [{row['feature_type']}] {row['feature_name']} "
                  f"(residual={row['residual_weight']:.4f})")
    
    # ==========================================================================
    # Step 8: Discipline crosswalk
    # ==========================================================================
    print("\n" + "=" * 70)
    print("DISCIPLINE CROSSWALK")
    print("=" * 70)
    
    crosswalk_df = compute_discipline_crosswalk(metadata, assignments, model.weights_)
    crosswalk_df.to_csv(PIPELINE_OUTPUT / "ikhwan_discipline_crosswalk.csv", index=False)
    print("✓ Saved ikhwan_discipline_crosswalk.csv")
    print(crosswalk_df.to_string(index=False))
    
    # ==========================================================================
    # Step 9: Save cluster assignments
    # ==========================================================================
    print("\n" + "=" * 70)
    print("SAVING CLUSTER ASSIGNMENTS")
    print("=" * 70)
    
    assignments_df = metadata.copy()
    assignments_df['cluster_id'] = assignments
    assignments_df['cluster_probability'] = probabilities.max(axis=1)
    
    assignments_df.to_csv(
        PIPELINE_OUTPUT / "ikhwan_cluster_assignments.csv",
        index=False
    )
    print("✓ Saved ikhwan_cluster_assignments.csv")
    
    # ==========================================================================
    # Step 10: Save K_eff results
    # ==========================================================================
    print("\n" + "=" * 70)
    print("SAVING FINAL RESULTS")
    print("=" * 70)
    
    k_eff_results = {
        'ikhwan': {
            'k_eff': float(k_eff_ikhwan),
            'n_active_clusters': int(len(active_clusters)),
            'gamma_used': DPGMM_WEIGHT_CONCENTRATION,
            'umap_params': {
                'n_components': UMAP_N_COMPONENTS,
                'n_neighbors': UMAP_N_NEIGHBORS,
                'min_dist': UMAP_MIN_DIST,
                'metric': UMAP_METRIC
            }
        },
        'control_authors': control_results,
        'gamma_sensitivity': sensitivity_df.to_dict('records')
    }
    
    with open(PIPELINE_OUTPUT / "ikhwan_k_eff_results.json", 'w') as f:
        json.dump(k_eff_results, f, indent=2)
    print("✓ Saved ikhwan_k_eff_results.json")
    
    with open(PIPELINE_OUTPUT / "control_experiment_results.json", 'w') as f:
        json.dump(control_results, f, indent=2)
    print("✓ Saved control_experiment_results.json")

    # ==========================================================================
    # Step 11: The "Boundary Test" (Authorial vs. Topical Shifts)
    # ==========================================================================
    print("\n" + "=" * 70)
    print("THE BOUNDARY TEST: Do cluster shifts align with treatise boundaries?")
    print("=" * 70)
    
    boundary_chunks = metadata[metadata['role'] == 'boundary']
    interior_chunks = metadata[metadata['role'] == 'interior']
    
    if len(boundary_chunks) > 0:
        # Calculate cluster entropy for boundaries vs interiors
        boundary_entropy = -np.sum(
            (boundary_chunks['cluster_id'].value_counts(normalize=True) * 
             np.log(boundary_chunks['cluster_id'].value_counts(normalize=True) + 1e-10))
        )
        interior_entropy = -np.sum(
            (interior_chunks['cluster_id'].value_counts(normalize=True) * 
             np.log(interior_chunks['cluster_id'].value_counts(normalize=True) + 1e-10))
        )
        
        print(f"  Interior chunks cluster entropy: {interior_entropy:.3f}")
        print(f"  Boundary chunks cluster entropy: {boundary_entropy:.3f}")
        
        if boundary_entropy > interior_entropy:
            print("  ➡️ RESULT: Boundaries are more fragmented across clusters.")
            print("     This strongly suggests the DP-GMM is detecting literal 'hand-offs'")
            print("     between different authors at the exact physical boundaries of the treatises.")
        else:
            print("  ➡️ RESULT: Boundaries are not more fragmented than interiors.")
            print("     The clusters may be driven more by topical/genre shifts than strict authorial boundaries.")
    
    # ==========================================================================
    # Summary
    # ==========================================================================
    total_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("MODULE 4 COMPLETE")
    print("=" * 70)
    print(f"Total runtime: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"\nIkhwan al-Safa K_eff = {k_eff_ikhwan:.3f}")
    print(f"Active clusters: {len(active_clusters)}")
    print(f"\nControl authors K_eff:")
    for author, res in control_results.items():
        if res.get('k_eff') is not None:
            print(f"  {author}: {res['k_eff']:.3f}")
    
    print(f"\nOutputs saved to {PIPELINE_OUTPUT}/:")
    print("  - ikhwan_cluster_assignments.csv")
    print("  - ikhwan_k_eff_results.json")
    print("  - ikhwan_cluster_signatures.csv")
    print("  - ikhwan_discipline_crosswalk.csv")
    print("  - umap_2d_embeddings.csv")
    print("  - control_experiment_results.json")
    print("  - umap_reducer_30d.joblib")
    print("  - umap_reducer_2d.joblib")
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("All 4 modules finished. Ready for paper writing.")
    print("=" * 70)


if __name__ == "__main__":
    main()