from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
from hmmlearn import hmm
import matplotlib.pyplot as plt
import warnings

from preprocessing import (
    load_arff, train_validation_test_split, DiscretizerWrapper,
    remove_outliers, standardize_features
)

# Import models from their respective files
from naive_bayes import train_categorical_nb, evaluate_accuracy
from train_visible_hmm_bucketizing import train_discrete_hmm

# Default strategy - can be changed to "uniform" for bucketizing
DEFAULT_STRATEGY = "uniform"

# Search configuration
COARSE_BIN_OPTIONS = [2, 5, 10, 15, 20, 25, 30, 40, 50]  # Coarse search
MIN_BINS = 2
MAX_BINS = 60
FINE_TUNE_ITERATIONS = 10  # Gradient descent iterations per model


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


def evaluate_categorical_nb(X_train_disc, y_train, X_val_disc, y_val):
    """Evaluate Categorical NB using function from naive_bayes.py"""
    model = train_categorical_nb(X_train_disc, y_train)
    return evaluate_accuracy(model, X_val_disc, y_val)


def evaluate_visible_hmm(X_train_disc, y_train, X_val_disc, y_val):
    # Map discretized rows to symbols
    def rows_to_symbols(df, vocab=None):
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
    
    X_train_seq, vocab = rows_to_symbols(X_train_disc)
    X_val_seq, _ = rows_to_symbols(X_val_disc, vocab)
    n_symbols = len(vocab)
    
    # Train HMM with MLE
    n_states = 2
    start_prob = np.array([np.mean(y_train == 0), np.mean(y_train == 1)])
    
    trans_mat = np.zeros((n_states, n_states))
    for t in range(len(y_train) - 1):
        trans_mat[int(y_train.iloc[t]), int(y_train.iloc[t+1])] += 1
    trans_mat = (trans_mat + 1e-6) / (trans_mat + 1e-6).sum(axis=1, keepdims=True)
    
    emission_prob = np.zeros((n_states, n_symbols))
    for t in range(len(y_train)):
        state = int(y_train.iloc[t])
        symbol = int(X_train_seq[t])
        if symbol < n_symbols:
            emission_prob[state, symbol] += 1
    emission_prob = (emission_prob + 1e-6) / (emission_prob + 1e-6).sum(axis=1, keepdims=True)
    
    model = hmm.CategoricalHMM(n_components=n_states, init_params="")
    model.startprob_ = start_prob
    model.transmat_ = trans_mat
    model.emissionprob_ = emission_prob
    
    try:
        y_pred = model.predict(X_val_seq.reshape(-1, 1))
        return accuracy_score(y_val, y_pred)
    except:
        return 0.0


def evaluate_hidden_hmm(X_train_disc, y_train, X_val_disc, y_val):
    """
    Evaluate Hidden HMM for eye state prediction.
    Hidden states = eye state (open/closed), Observations = discretized EEG symbols.
    Automatically flips predictions if accuracy < 50% (arbitrary label assignment).
    """
    import warnings
    
    # Convert rows to symbols, mapping unseen symbols to a special "unknown" token
    def rows_to_symbols(df, vocab=None, fit=True):
        symbols = []
        if vocab is None:
            vocab = {}
        next_id = len(vocab)
        for _, row in df.iterrows():
            sig = tuple(row.values.astype(int))
            if sig not in vocab:
                if fit:
                    vocab[sig] = next_id
                    next_id += 1
                else:
                    # Map unseen symbols to 0 (most common)
                    symbols.append(0)
                    continue
            symbols.append(vocab[sig])
        return np.array(symbols), vocab
    
    try:
        X_train_seq, vocab = rows_to_symbols(X_train_disc, fit=True)
        X_val_seq, _ = rows_to_symbols(X_val_disc, vocab, fit=False)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = hmm.CategoricalHMM(n_components=2, n_iter=100, random_state=42)
            model.fit(X_train_seq.reshape(-1, 1))
            
            # Decode hidden states (predicted eye states)
            _, y_pred = model.decode(X_val_seq.reshape(-1, 1))
        
        # Check both alignments since HMM states are arbitrary
        acc_normal = accuracy_score(y_val, y_pred)
        acc_flipped = accuracy_score(y_val, 1 - y_pred)
        
        return max(acc_normal, acc_flipped)
    except Exception as e:
        print(f"    Hidden HMM error: {e}")
        return 0.0


def tune_bins(arff_path: str = "EEG Eye State.arff", 
              strategy: str = DEFAULT_STRATEGY):
    """
    Tune bin count for each model using gradient descent-style optimization.
    1. Coarse search to find promising regions
    2. Fine-tuning with gradient descent around the best values
    Returns the best bin count for each model based on validation accuracy.
    """
    print("=" * 60)
    print("GRADIENT DESCENT BIN TUNING")
    print("=" * 60)
    
    # Load and preprocess data
    X, y = load_arff(arff_path)
    X = remove_outliers(X, method="replace")
    
    X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
        X, y, val_size=0.2, test_size=0.2, random_state=42
    )
    
    # Standardize
    X_train_scaled, scaler = standardize_features(X_train)
    X_val_scaled, _ = standardize_features(X_val, scaler)
    X_test_scaled, _ = standardize_features(X_test, scaler)
    
    # Cache for evaluated bin counts (to avoid re-evaluation)
    nb_cache = {}
    hmm_cache = {}
    hidden_cache = {}
    
    def get_discretized(n_bins):
        """Get discretized data for a given bin count."""
        disc = DiscretizerWrapper(n_bins=n_bins, strategy=strategy)
        X_train_disc = disc.fit_transform(X_train_scaled)
        X_val_disc = disc.transform(X_val_scaled)
        return X_train_disc, X_val_disc
    
    def eval_nb(n_bins):
        if n_bins in nb_cache:
            return nb_cache[n_bins]
        X_train_disc, X_val_disc = get_discretized(n_bins)
        acc = evaluate_categorical_nb(X_train_disc, y_train, X_val_disc, y_val)
        nb_cache[n_bins] = acc
        return acc
    
    def eval_hmm(n_bins):
        if n_bins in hmm_cache:
            return hmm_cache[n_bins]
        X_train_disc, X_val_disc = get_discretized(n_bins)
        acc = evaluate_visible_hmm(X_train_disc, y_train, X_val_disc, y_val)
        hmm_cache[n_bins] = acc
        return acc
    
    def eval_hidden(n_bins):
        if n_bins in hidden_cache:
            return hidden_cache[n_bins]
        X_train_disc, X_val_disc = get_discretized(n_bins)
        acc = evaluate_hidden_hmm(X_train_disc, y_train, X_val_disc, y_val)
        hidden_cache[n_bins] = acc
        return acc
    
    def gradient_descent_tune(eval_func, name, cache):
        """
        Gradient descent-style optimization for bin count.
        1. Coarse search to find best region
        2. Fine-tune with adaptive step size
        """
        print(f"\n--- Tuning {name} ---")
        
        # Phase 1: Coarse search
        print("Phase 1: Coarse search...")
        coarse_results = {}
        for n_bins in COARSE_BIN_OPTIONS:
            acc = eval_func(n_bins)
            coarse_results[n_bins] = acc
            print(f"  {n_bins} bins: {acc:.4f}")
        
        # Find best from coarse search
        best_coarse = max(coarse_results.keys(), key=lambda k: coarse_results[k])
        best_acc = coarse_results[best_coarse]
        print(f"  Best coarse: {best_coarse} bins ({best_acc:.4f})")
        
        # Phase 2: Gradient descent fine-tuning
        print(f"Phase 2: Gradient descent from {best_coarse} bins...")
        
        current_bins = best_coarse
        step_size = 5  # Initial step size
        min_step = 1
        
        for iteration in range(FINE_TUNE_ITERATIONS):
            # Compute numerical gradient (finite difference)
            bins_minus = max(MIN_BINS, current_bins - step_size)
            bins_plus = min(MAX_BINS, current_bins + step_size)
            
            acc_current = eval_func(current_bins)
            acc_minus = eval_func(bins_minus) if bins_minus != current_bins else acc_current
            acc_plus = eval_func(bins_plus) if bins_plus != current_bins else acc_current
            
            # Determine gradient direction (maximize accuracy)
            if acc_plus > acc_current and acc_plus >= acc_minus:
                # Move up (more bins)
                new_bins = bins_plus
                gradient_dir = "+"
            elif acc_minus > acc_current and acc_minus > acc_plus:
                # Move down (fewer bins)
                new_bins = bins_minus
                gradient_dir = "-"
            else:
                # Local optimum found, reduce step size
                step_size = max(min_step, step_size // 2)
                if step_size == min_step and acc_current >= max(acc_minus, acc_plus):
                    print(f"  Iter {iteration+1}: Converged at {current_bins} bins ({acc_current:.4f})")
                    break
                gradient_dir = "="
                new_bins = current_bins
            
            if new_bins != current_bins:
                print(f"  Iter {iteration+1}: {current_bins} -> {new_bins} bins ({gradient_dir}) acc={eval_func(new_bins):.4f}")
                current_bins = new_bins
            else:
                print(f"  Iter {iteration+1}: {current_bins} bins (step={step_size}) acc={acc_current:.4f}")
        
        # Phase 3: Local exhaustive search around best
        print(f"Phase 3: Local search around {current_bins}...")
        search_range = range(max(MIN_BINS, current_bins - 3), min(MAX_BINS + 1, current_bins + 4))
        for n_bins in search_range:
            acc = eval_func(n_bins)
            if acc > best_acc:
                best_acc = acc
                current_bins = n_bins
        
        print(f"  Final: {current_bins} bins ({best_acc:.4f})")
        return current_bins, best_acc, cache
    
    # Tune each model independently
    best_nb_bins, best_nb_acc, _ = gradient_descent_tune(eval_nb, "Categorical Naive Bayes", nb_cache)
    best_hmm_bins, best_hmm_acc, _ = gradient_descent_tune(eval_hmm, "Visible HMM", hmm_cache)
    best_hidden_bins, best_hidden_acc, _ = gradient_descent_tune(eval_hidden, "Hidden HMM", hidden_cache)
    
    # Print all evaluated points for each model
    print("\n" + "=" * 60)
    print("CATEGORICAL NAIVE BAYES - ALL EVALUATED POINTS")
    print("=" * 60)
    print(f"\n{'Bins':<6} {'Accuracy':<10}")
    print("-" * 20)
    for n_bins in sorted(nb_cache.keys()):
        marker = " <-- BEST" if n_bins == best_nb_bins else ""
        print(f"{n_bins:<6} {nb_cache[n_bins]:<10.4f}{marker}")
    
    print("\n" + "=" * 60)
    print("VISIBLE HMM - ALL EVALUATED POINTS")
    print("=" * 60)
    print(f"\n{'Bins':<6} {'Accuracy':<10}")
    print("-" * 20)
    for n_bins in sorted(hmm_cache.keys()):
        marker = " <-- BEST" if n_bins == best_hmm_bins else ""
        print(f"{n_bins:<6} {hmm_cache[n_bins]:<10.4f}{marker}")
    
    print("\n" + "=" * 60)
    print("HIDDEN HMM - ALL EVALUATED POINTS")
    print("=" * 60)
    print(f"\n{'Bins':<6} {'Accuracy':<10}")
    print("-" * 20)
    for n_bins in sorted(hidden_cache.keys()):
        marker = " <-- BEST" if n_bins == best_hidden_bins else ""
        print(f"{n_bins:<6} {hidden_cache[n_bins]:<10.4f}{marker}")
    
    print("\n" + "=" * 60)
    print("OPTIMAL BIN COUNTS")
    print("=" * 60)
    print(f"  Categorical NB: {best_nb_bins} bins (accuracy: {best_nb_acc:.4f})")
    print(f"  Visible HMM:    {best_hmm_bins} bins (accuracy: {best_hmm_acc:.4f})")
    print(f"  Hidden HMM:     {best_hidden_bins} bins (accuracy: {best_hidden_acc:.4f})")
    print(f"  Strategy:       {strategy}")
    
    # Final test evaluation with best bins for each model
    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)
    
    X_trainval = pd.concat([X_train_scaled, X_val_scaled])
    y_trainval = pd.concat([y_train, y_val])
    
    # Test Categorical NB
    disc_nb = DiscretizerWrapper(n_bins=best_nb_bins, strategy=strategy)
    X_trainval_disc_nb = disc_nb.fit_transform(X_trainval)
    X_test_disc_nb = disc_nb.transform(X_test_scaled)
    nb_test_acc = evaluate_categorical_nb(X_trainval_disc_nb, y_trainval, X_test_disc_nb, y_test)
    print(f"Categorical NB (bins={best_nb_bins}): {nb_test_acc:.4f} ({nb_test_acc*100:.2f}%)")
    
    # Test Visible HMM
    disc_hmm = DiscretizerWrapper(n_bins=best_hmm_bins, strategy=strategy)
    X_trainval_disc_hmm = disc_hmm.fit_transform(X_trainval)
    X_test_disc_hmm = disc_hmm.transform(X_test_scaled)
    hmm_test_acc = evaluate_visible_hmm(X_trainval_disc_hmm, y_trainval, X_test_disc_hmm, y_test)
    print(f"Visible HMM (bins={best_hmm_bins}):    {hmm_test_acc:.4f} ({hmm_test_acc*100:.2f}%)")
    
    # Test Hidden HMM
    disc_hidden = DiscretizerWrapper(n_bins=best_hidden_bins, strategy=strategy)
    X_trainval_disc_hidden = disc_hidden.fit_transform(X_trainval)
    X_test_disc_hidden = disc_hidden.transform(X_test_scaled)
    hidden_test_acc = evaluate_hidden_hmm(X_trainval_disc_hidden, y_trainval, X_test_disc_hidden, y_test)
    print(f"Hidden HMM (bins={best_hidden_bins}):    {hidden_test_acc:.4f} ({hidden_test_acc*100:.2f}%)")
    
    return {
        'best_nb_bins': best_nb_bins,
        'best_hmm_bins': best_hmm_bins,
        'best_hidden_bins': best_hidden_bins,
        'strategy': strategy,
        'nb_results': nb_cache,
        'hmm_results': hmm_cache,
        'hidden_hmm_results': hidden_cache,
        'test_accuracy_nb': nb_test_acc,
        'test_accuracy_hmm': hmm_test_acc,
        'test_accuracy_hidden': hidden_test_acc
    }


def update_preprocessing_config(nb_bins: int, hmm_bins: int, hidden_bins: int, strategy: str = DEFAULT_STRATEGY):
    """
    Update the per-model bin counts in preprocessing.py
    """
    import re
    with open('preprocessing.py', 'r') as f:
        content = f.read()
    
    content = re.sub(
        r'BINS_CATEGORICAL_NB = \d+',
        f'BINS_CATEGORICAL_NB = {nb_bins}',
        content
    )
    content = re.sub(
        r'BINS_VISIBLE_HMM = \d+',
        f'BINS_VISIBLE_HMM = {hmm_bins}',
        content
    )
    content = re.sub(
        r'BINS_HIDDEN_HMM = \d+',
        f'BINS_HIDDEN_HMM = {hidden_bins}',
        content
    )
    content = re.sub(
        r'STANDARD_STRATEGY = "[^"]+"',
        f'STANDARD_STRATEGY = "{strategy}"',
        content
    )
    
    with open('preprocessing.py', 'w') as f:
        f.write(content)
    
    print(f"\nUpdated preprocessing.py:")
    print(f"  BINS_CATEGORICAL_NB = {nb_bins}")
    print(f"  BINS_VISIBLE_HMM = {hmm_bins}")
    print(f"  BINS_HIDDEN_HMM = {hidden_bins}")
    print(f"  STANDARD_STRATEGY = \"{strategy}\"")


def plot_accuracy_vs_bins(result: dict):
    """
    Create plots showing accuracy vs number of bins for each model.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Helper to sort and extract data
    def get_sorted_data(cache):
        bins = sorted(cache.keys())
        accs = [cache[b] for b in bins]
        return bins, accs
    
    # Plot 1: Categorical NB
    nb_bins, nb_accs = get_sorted_data(result['nb_results'])
    axes[0].plot(nb_bins, nb_accs, 'b-o', linewidth=2, markersize=6)
    axes[0].axvline(x=result['best_nb_bins'], color='r', linestyle='--', 
                    label=f"Best: {result['best_nb_bins']} bins")
    axes[0].scatter([result['best_nb_bins']], [result['nb_results'][result['best_nb_bins']]], 
                    color='red', s=150, zorder=5, marker='*')
    axes[0].set_xlabel('Number of Bins', fontsize=12)
    axes[0].set_ylabel('Validation Accuracy', fontsize=12)
    axes[0].set_title('Categorical Naive Bayes', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0.5, max(nb_accs) + 0.02])
    
    # Plot 2: Visible HMM
    hmm_bins, hmm_accs = get_sorted_data(result['hmm_results'])
    axes[1].plot(hmm_bins, hmm_accs, 'g-o', linewidth=2, markersize=6)
    axes[1].axvline(x=result['best_hmm_bins'], color='r', linestyle='--',
                    label=f"Best: {result['best_hmm_bins']} bins")
    axes[1].scatter([result['best_hmm_bins']], [result['hmm_results'][result['best_hmm_bins']]], 
                    color='red', s=150, zorder=5, marker='*')
    axes[1].set_xlabel('Number of Bins', fontsize=12)
    axes[1].set_ylabel('Validation Accuracy', fontsize=12)
    axes[1].set_title('Visible HMM', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0.4, max(hmm_accs) + 0.02])
    
    # Plot 3: Hidden HMM
    hidden_bins, hidden_accs = get_sorted_data(result['hidden_hmm_results'])
    axes[2].plot(hidden_bins, hidden_accs, 'm-o', linewidth=2, markersize=6)
    axes[2].axvline(x=result['best_hidden_bins'], color='r', linestyle='--',
                    label=f"Best: {result['best_hidden_bins']} bins")
    axes[2].scatter([result['best_hidden_bins']], [result['hidden_hmm_results'][result['best_hidden_bins']]], 
                    color='red', s=150, zorder=5, marker='*')
    axes[2].set_xlabel('Number of Bins', fontsize=12)
    axes[2].set_ylabel('Validation Accuracy', fontsize=12)
    axes[2].set_title('Hidden HMM', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([0.5, max(hidden_accs) + 0.02])
    
    plt.suptitle(f'Accuracy vs Number of Bins (Strategy: {result["strategy"]})', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('accuracy_vs_bins.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: accuracy_vs_bins.png")
    plt.show()


if __name__ == "__main__":
    result = tune_bins()
    
    # Create plots
    plot_accuracy_vs_bins(result)
    
    # Update preprocessing.py with optimal values for each model
    update_preprocessing_config(
        result['best_nb_bins'], 
        result['best_hmm_bins'],
        result['best_hidden_bins'],
        result['strategy']
    )
    
    print(f"\n" + "=" * 60)
    print("CONFIGURATION UPDATED")
    print("=" * 60)
    print(f"Each model will now use its optimal bin count:")
    print(f"  Categorical NB: BINS_CATEGORICAL_NB = {result['best_nb_bins']}")
    print(f"  Visible HMM:    BINS_VISIBLE_HMM = {result['best_hmm_bins']}")
    print(f"  Hidden HMM:     BINS_HIDDEN_HMM = {result['best_hidden_bins']}")
    print(f"\nRe-run models to use the tuned bin counts.")
