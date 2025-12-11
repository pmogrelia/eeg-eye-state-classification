import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.metrics import accuracy_score
from preprocessing import (
    load_arff, remove_outliers, DiscretizerWrapper, train_validation_test_split, 
    standardize_features, BINS_HIDDEN_HMM
)

# Use uniform (fixed-size) bucketizing instead of kmeans
HIDDEN_HMM_STRATEGY = "uniform"


def rows_to_symbols(X_disc, vocab=None):
    """Convert each row of discretized features to a single symbol ID using fixed-size buckets.
    
    Unknown symbols (not in vocab) are mapped to the most common symbol (0).
    """
    symbols = []
    if vocab is None:
        vocab = {}
    next_id = len(vocab)
    for _, row in X_disc.iterrows():
        sig = tuple(row.values.astype(int))
        if sig not in vocab:
            if next_id == len(vocab):  # We're building vocab
                vocab[sig] = next_id
                next_id += 1
            else:  # Vocab is frozen, map unknown to 0
                symbols.append(0)
                continue
        symbols.append(vocab[sig])
    return np.array(symbols), vocab


def rows_to_symbols_train(X_disc):
    """Build vocabulary from training data."""
    vocab = {}
    symbols = []
    for _, row in X_disc.iterrows():
        sig = tuple(row.values.astype(int))
        if sig not in vocab:
            vocab[sig] = len(vocab)
        symbols.append(vocab[sig])
    return np.array(symbols), vocab


def rows_to_symbols_apply(X_disc, vocab):
    """Apply vocabulary to new data, mapping unknown symbols to most frequent."""
    symbols = []
    unknown_count = 0
    for _, row in X_disc.iterrows():
        sig = tuple(row.values.astype(int))
        if sig in vocab:
            symbols.append(vocab[sig])
        else:
            symbols.append(0)  # Map unknown to symbol 0
            unknown_count += 1
    if unknown_count > 0:
        print(f"    (Mapped {unknown_count} unknown symbols to symbol 0)")
    return np.array(symbols)

def train_hidden_hmm(X_train_seq, n_symbols, n_states=2, n_iter=100, random_state=42):
    """
    Train a Hidden Markov Model where:
    - Hidden states = eye state (open/closed) - what we want to predict
    - Observations = discretized EEG symbol sequence
    """
    model = hmm.CategoricalHMM(
        n_components=n_states, 
        n_iter=n_iter, 
        random_state=random_state
    )
    model.fit(X_train_seq.reshape(-1, 1))
    return model


def predict_eye_state(model, X_seq):
    """
    Use Viterbi algorithm to decode the most likely sequence of hidden states (eye states)
    """
    _, hidden_states = model.decode(X_seq.reshape(-1, 1))
    return hidden_states


def align_predictions(y_true, y_pred):
    """
    HMM hidden states are arbitrary (0 or 1), so we need to check which 
    alignment gives better accuracy and flip if needed.
    """
    acc_normal = accuracy_score(y_true, y_pred)
    acc_flipped = accuracy_score(y_true, 1 - y_pred)
    
    if acc_flipped > acc_normal:
        return 1 - y_pred, acc_flipped, True
    return y_pred, acc_normal, False

def analyze_hidden_states(model, X_train_seq, y_train):
    """
    See what the hidden states actually correspond to.
    """
    print("\n" + "="*60)
    print("HIDDEN STATE ANALYSIS")
    print("="*60)
    
    # Decode hidden states
    _, hidden_states = model.decode(X_train_seq.reshape(-1, 1))
    
    # Check correspondence with eye states
    for state_id in range(model.n_components):
        mask = (hidden_states == state_id)
        count = mask.sum()
        
        if count > 0:
            eye_closed = (y_train.values[mask] == 0).sum()
            eye_open = (y_train.values[mask] == 1).sum()
            pct_closed = eye_closed / count * 100
            pct_open = eye_open / count * 100
            
            print(f"\nHidden State {state_id}:")
            print(f"  Total samples: {count}")
            print(f"  Eyes CLOSED: {eye_closed} ({pct_closed:.1f}%)")
            print(f"  Eyes OPEN: {eye_open} ({pct_open:.1f}%)")
            
            if pct_closed > 60:
                print(f"  → Seems to represent: EYES CLOSED")
            elif pct_open > 60:
                print(f"  → Seems to represent: EYES OPEN")
            else:
                print(f"  → Mixed/unclear pattern")
    
    print("="*60)

# Add to main() after training:


def main():

    N_STATES = 2
    N_ITER = 100
    RANDOM_STATE = 42

    print("="*60)
    print("Hidden Eye State HMM (with Fixed-Size Buckets)")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Hidden states: {N_STATES}")
    print(f"  Bins per channel: {BINS_HIDDEN_HMM}")
    print(f"  Binning strategy: {HIDDEN_HMM_STRATEGY} (fixed-size buckets)")
    
    # Load data
    print("\n" + "-"*60)
    print("Loading data...")
    X, y = load_arff('EEG Eye State.arff')
    print(f"  Loaded {len(X)} samples with {len(X.columns)} EEG channels")
    
    # Remove outliers
    X_clean = remove_outliers(X, method="replace")
    
    # Split data
    print("\nSplitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
        X_clean, y, val_size=0.2, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_train)}")
    print(f"  Validation: {len(X_val)}")
    print(f"  Test: {len(X_test)}")
    
    # Standardize
    X_train_scaled, scaler = standardize_features(X_train)
    X_val_scaled, _ = standardize_features(X_val, scaler)
    X_test_scaled, _ = standardize_features(X_test, scaler)
    
    # Discretize with uniform (fixed-size) buckets
    print(f"\nDiscretizing with {BINS_HIDDEN_HMM} bins ({HIDDEN_HMM_STRATEGY})...")
    disc = DiscretizerWrapper(n_bins=BINS_HIDDEN_HMM, strategy=HIDDEN_HMM_STRATEGY)
    X_train_disc = disc.fit_transform(X_train_scaled)
    X_val_disc = disc.transform(X_val_scaled)
    X_test_disc = disc.transform(X_test_scaled)
    
    # Convert discretized rows to symbol sequences (fixed-size buckets)
    print("\n" + "-"*60)
    print("Converting to symbol sequences using fixed-size buckets...")
    X_train_seq, vocab = rows_to_symbols_train(X_train_disc)
    X_val_seq = rows_to_symbols_apply(X_val_disc, vocab)
    X_test_seq = rows_to_symbols_apply(X_test_disc, vocab)
    n_symbols = len(vocab)
    
    print(f"  Train sequence length: {len(X_train_seq)}")
    print(f"  Unique symbols (vocabulary size): {n_symbols}")
    
    # Train Hidden HMM
    print("\n" + "-"*60)
    print("Training Hidden HMM (unsupervised - no eye labels provided)...")
    model = train_hidden_hmm(
        X_train_seq, 
        n_symbols=n_symbols, 
        n_states=N_STATES, 
        n_iter=N_ITER,
        random_state=RANDOM_STATE
    )
    print("  Training complete!")
    
    # Predict on validation set to determine label alignment
    print("\n" + "-"*60)
    print("Validating and aligning labels...")
    y_val_pred = predict_eye_state(model, X_val_seq)
    y_val_pred, val_acc, flipped = align_predictions(y_val.values, y_val_pred)
    
    print(f"  Validation accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    if flipped:
        print(f"  Labels were flipped for alignment")
    
    # Predict on test set
    print("\n" + "-"*60)
    print("Testing on held-out test set...")
    y_test_pred = predict_eye_state(model, X_test_seq)
    
    # Apply same alignment as validation
    if flipped:
        y_test_pred = 1 - y_test_pred
    
    test_acc = accuracy_score(y_test.values, y_test_pred)
    
    print(f"  Test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    analyze_hidden_states(model, X_train_seq, y_train)
    # Print detailed model information
    
    # Final summary
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"Test Accuracy:       {test_acc:.4f} ({test_acc*100:.2f}%)")
    print("="*60)
    
    return {
        'model': model,
        'vocab': vocab,
        'n_symbols': n_symbols,
        'val_accuracy': val_acc,
        'test_accuracy': test_acc,
        'labels_flipped': flipped
    }

if __name__ == "__main__":
    results = main()

