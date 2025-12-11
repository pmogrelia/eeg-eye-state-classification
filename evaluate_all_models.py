"""
Multi-seed evaluation script for all models.
Runs experiments with 3 random seeds and reports mean ± std for test accuracy.
"""
import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from hmmlearn import hmm
import warnings

from preprocessing import (
    load_arff, train_validation_test_split, DiscretizerWrapper,
    remove_outliers, standardize_features,
    BINS_CATEGORICAL_NB, BINS_VISIBLE_HMM, STANDARD_STRATEGY
)

# Random seeds for reproducibility
RANDOM_SEEDS = [42, 123, 456]

# Hidden HMM settings
N_HIDDEN_STATES = 10
N_HMM_RESTARTS = 10


def rows_to_symbols(df, vocab=None):
    """Convert each row of discretized features to a single symbol ID."""
    symbols = []
    if vocab is None:
        vocab = {}
    next_id = len(vocab)
    for _, row in df.iterrows():
        sig = tuple(row.values.astype(int))
        if sig not in vocab:
            vocab[sig] = next_id
            next_id += 1
        symbols.append(vocab[sig])
    return np.array(symbols), vocab


def evaluate_categorical_nb(X_train, y_train, X_test, y_test, n_bins, strategy):
    """Evaluate Categorical Naive Bayes."""
    disc = DiscretizerWrapper(n_bins=n_bins, strategy=strategy)
    X_train_disc = disc.fit_transform(X_train)
    X_test_disc = disc.transform(X_test)
    
    model = CategoricalNB()
    model.fit(X_train_disc, y_train)
    y_pred = model.predict(X_test_disc)
    return accuracy_score(y_test, y_pred)


def evaluate_visible_hmm(X_train, y_train, X_test, y_test, n_bins, strategy):
    """Evaluate Visible HMM (eye state is visible/known)."""
    disc = DiscretizerWrapper(n_bins=n_bins, strategy=strategy)
    X_train_disc = disc.fit_transform(X_train)
    X_test_disc = disc.transform(X_test)
    
    X_train_seq, vocab = rows_to_symbols(X_train_disc)
    X_test_seq, _ = rows_to_symbols(X_test_disc, vocab)
    n_symbols = len(vocab)
    
    # MLE estimation of HMM parameters
    n_states = 2
    y_train_arr = y_train.values if hasattr(y_train, 'values') else y_train
    y_test_arr = y_test.values if hasattr(y_test, 'values') else y_test
    
    start_prob = np.array([np.mean(y_train_arr == 0), np.mean(y_train_arr == 1)])
    
    trans_mat = np.zeros((n_states, n_states))
    for t in range(len(y_train_arr) - 1):
        trans_mat[int(y_train_arr[t]), int(y_train_arr[t+1])] += 1
    trans_mat = (trans_mat + 1e-6) / (trans_mat + 1e-6).sum(axis=1, keepdims=True)
    
    emission_prob = np.zeros((n_states, n_symbols))
    for t in range(len(y_train_arr)):
        state = int(y_train_arr[t])
        symbol = int(X_train_seq[t])
        if symbol < n_symbols:
            emission_prob[state, symbol] += 1
    emission_prob = (emission_prob + 1e-6) / (emission_prob + 1e-6).sum(axis=1, keepdims=True)
    
    model = hmm.CategoricalHMM(n_components=n_states, init_params="")
    model.startprob_ = start_prob
    model.transmat_ = trans_mat
    model.emissionprob_ = emission_prob
    
    try:
        y_pred = model.predict(X_test_seq.reshape(-1, 1))
        return accuracy_score(y_test_arr, y_pred)
    except:
        return 0.0


def evaluate_linear_regression(X_train, y_train, X_test, y_test):
    """Evaluate Linear Regression (threshold at 0.5 for classification)."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred_continuous = model.predict(X_test)
    y_pred = (y_pred_continuous >= 0.5).astype(int)
    y_test_arr = y_test.values if hasattr(y_test, 'values') else y_test
    return accuracy_score(y_test_arr, y_pred)


def evaluate_hidden_hmm(X_train, y_train, X_test, y_test, n_states=N_HIDDEN_STATES, n_restarts=N_HMM_RESTARTS, seed=42):
    """
    Evaluate Hidden HMM (Gaussian on continuous features).
    Uses multiple hidden states and learns mapping to eye states.
    """
    X_train_np = X_train.values if hasattr(X_train, 'values') else X_train
    X_test_np = X_test.values if hasattr(X_test, 'values') else X_test
    y_train_arr = y_train.values if hasattr(y_train, 'values') else y_train
    y_test_arr = y_test.values if hasattr(y_test, 'values') else y_test
    
    # Train with multiple restarts
    best_model = None
    best_score = float('-inf')
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        
        for restart in range(n_restarts):
            model = hmm.GaussianHMM(
                n_components=n_states,
                covariance_type="diag",
                n_iter=100,
                random_state=seed + restart * 100,
                init_params="stmc"
            )
            
            try:
                model.fit(X_train_np)
                score = model.score(X_train_np)
                if score > best_score:
                    best_score = score
                    best_model = model
            except:
                continue
    
    if best_model is None:
        return 0.0
    
    # Decode hidden states
    _, hidden_states_train = best_model.decode(X_train_np)
    _, hidden_states_test = best_model.decode(X_test_np)
    
    # Learn mapping from hidden states to eye states
    mapping = {}
    for h in range(n_states):
        mask = (hidden_states_train == h)
        count_eye0 = np.sum((mask) & (y_train_arr == 0))
        count_eye1 = np.sum((mask) & (y_train_arr == 1))
        mapping[h] = 0 if count_eye0 >= count_eye1 else 1
    
    # Apply mapping
    y_pred = np.array([mapping[h] for h in hidden_states_test])
    return accuracy_score(y_test_arr, y_pred)


def run_all_experiments():
    """Run all models with multiple random seeds."""
    print("=" * 70)
    print("MULTI-SEED MODEL EVALUATION")
    print(f"Random seeds: {RANDOM_SEEDS}")
    print("=" * 70)
    
    # Load data once
    print("\nLoading data...")
    X, y = load_arff('EEG Eye State.arff')
    X = remove_outliers(X, method="replace")
    
    # Store results
    results = {
        'Categorical NB': [],
        'Visible HMM': [],
        'Hidden HMM': [],
        'Linear Regression': []
    }
    
    for seed in RANDOM_SEEDS:
        print(f"\n{'='*70}")
        print(f"SEED: {seed}")
        print("=" * 70)
        
        # Split data with this seed
        X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
            X, y, val_size=0.2, test_size=0.2, random_state=seed
        )
        
        # Combine train+val for final training
        X_trainval = pd.concat([X_train, X_val])
        y_trainval = pd.concat([y_train, y_val])
        
        # Standardize
        X_trainval_scaled, scaler = standardize_features(X_trainval)
        X_test_scaled, _ = standardize_features(X_test, scaler)
        
        # Categorical Naive Bayes
        print(f"\nCategorical NB (bins={BINS_CATEGORICAL_NB}, strategy={STANDARD_STRATEGY})...")
        acc_nb = evaluate_categorical_nb(
            X_trainval_scaled, y_trainval, X_test_scaled, y_test,
            n_bins=BINS_CATEGORICAL_NB, strategy=STANDARD_STRATEGY
        )
        results['Categorical NB'].append(acc_nb)
        print(f"  Test accuracy: {acc_nb:.4f} ({acc_nb*100:.2f}%)")
        
        # Visible HMM
        print(f"\nVisible HMM (bins={BINS_VISIBLE_HMM}, strategy={STANDARD_STRATEGY})...")
        acc_vhmm = evaluate_visible_hmm(
            X_trainval_scaled, y_trainval, X_test_scaled, y_test,
            n_bins=BINS_VISIBLE_HMM, strategy=STANDARD_STRATEGY
        )
        results['Visible HMM'].append(acc_vhmm)
        print(f"  Test accuracy: {acc_vhmm:.4f} ({acc_vhmm*100:.2f}%)")
        
        # Hidden HMM (Gaussian)
        print(f"\nHidden HMM (Gaussian, {N_HIDDEN_STATES} hidden states)...")
        acc_hhmm = evaluate_hidden_hmm(
            X_trainval_scaled, y_trainval, X_test_scaled, y_test,
            n_states=N_HIDDEN_STATES, n_restarts=N_HMM_RESTARTS, seed=seed
        )
        results['Hidden HMM'].append(acc_hhmm)
        print(f"  Test accuracy: {acc_hhmm:.4f} ({acc_hhmm*100:.2f}%)")
        
        # Linear Regression
        print(f"\nLinear Regression (continuous features)...")
        acc_lr = evaluate_linear_regression(
            X_trainval_scaled, y_trainval, X_test_scaled, y_test
        )
        results['Linear Regression'].append(acc_lr)
        print(f"  Test accuracy: {acc_lr:.4f} ({acc_lr*100:.2f}%)")
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY: MEAN ± STD ACROSS 3 SEEDS")
    print("=" * 70)
    print(f"\n{'Model':<20} | {'Mean':>10} | {'Std':>10} | {'Results'}")
    print("-" * 70)
    
    for model_name, accs in results.items():
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        accs_str = ', '.join([f"{a:.4f}" for a in accs])
        print(f"{model_name:<20} | {mean_acc:>10.4f} | {std_acc:>10.4f} | [{accs_str}]")
    
    print("\n" + "=" * 70)
    print("FORMATTED FOR REPORT")
    print("=" * 70)
    for model_name, accs in results.items():
        mean_acc = np.mean(accs) * 100
        std_acc = np.std(accs) * 100
        print(f"{model_name}: {mean_acc:.2f}% ± {std_acc:.2f}%")
    
    return results


if __name__ == "__main__":
    run_all_experiments()
