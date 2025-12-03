import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.metrics import accuracy_score
from preprocessing import (
    load_arff, remove_outliers, DiscretizerWrapper, train_validation_test_split, 
    standardize_features, BINS_HIDDEN_HMM, STANDARD_STRATEGY
)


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


def train_hidden_hmm(X_train_seq, n_symbols, n_states=2):
    """
    Train a Hidden Markov Model where:
    - Hidden states = eye state (open/closed) - what we want to predict
    - Observations = discretized EEG symbol sequence
    """
    model = hmm.CategoricalHMM(
        n_components=n_states, 
        n_iter=100, 
        random_state=42
    )
    model.n_features = n_symbols  # Set number of possible symbols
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


def main():
    print("Loading data...")
    X, y = load_arff('EEG Eye State.arff')
    X_clean = remove_outliers(X, method="replace")

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
        X_clean, y, val_size=0.2, test_size=0.2, random_state=42
    )

    # Standardize
    X_train_scaled, scaler = standardize_features(X_train)
    X_val_scaled, _ = standardize_features(X_val, scaler)
    X_test_scaled, _ = standardize_features(X_test, scaler)

    # Discretize using shared bin configuration
    print(f"Discretizing with {BINS_HIDDEN_HMM} bins ({STANDARD_STRATEGY})...")
    disc = DiscretizerWrapper(n_bins=BINS_HIDDEN_HMM, strategy=STANDARD_STRATEGY)
    X_train_disc = disc.fit_transform(X_train_scaled)
    X_val_disc = disc.transform(X_val_scaled)
    X_test_disc = disc.transform(X_test_scaled)

    # Convert to symbol sequences
    print("Converting to symbol sequences...")
    X_train_seq, vocab = rows_to_symbols(X_train_disc)
    X_val_seq, _ = rows_to_symbols(X_val_disc, vocab)
    X_test_seq, _ = rows_to_symbols(X_test_disc, vocab)
    n_symbols = len(vocab)
    print(f"Vocabulary size: {n_symbols} unique EEG patterns")

    # Train Hidden HMM
    print("Training Hidden HMM...")
    model = train_hidden_hmm(X_train_seq, n_symbols, n_states=2)

    # Predict on validation set to determine label alignment
    y_val_pred = predict_eye_state(model, X_val_seq)
    y_val_pred, val_acc, flipped = align_predictions(y_val.values, y_val_pred)
    print(f"Validation accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    if flipped:
        print("(Labels were flipped for alignment)")

    # Predict on test set
    y_test_pred = predict_eye_state(model, X_test_seq)
    if flipped:
        y_test_pred = 1 - y_test_pred
    
    test_acc = accuracy_score(y_test.values, y_test_pred)
    print(f"Test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    # Show model parameters
    print("\n--- Model Parameters ---")
    print(f"Start probabilities: {model.startprob_}")
    print(f"Transition matrix:\n{model.transmat_}")


if __name__ == "__main__":
    main()





