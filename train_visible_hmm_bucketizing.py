import pandas as pd
import numpy as np
from hmmlearn import hmm

from preprocessing import (
    load_arff, remove_outliers, DiscretizerWrapper, train_validation_test_split, 
    standardize_features, BINS_VISIBLE_HMM
)

# This file uses UNIFORM (equal-width) bucketizing, not k-means
BUCKETIZE_STRATEGY = "uniform"

class SymbolMapper:
    def __init__(self):
        """
        Maps a row of 14 bin indices (e.g., [0, 1, 0, 1...]) 
        to a single unique integer ID (e.g., 5).
        """
        self.vocab = {} 
        self.next_id = 0
    
    def transform(self, df_binned):
        symbol_sequence = []
        
        for _, row in df_binned.iterrows():
            signature = tuple(row.astype(int).values)
            
            if signature not in self.vocab:
                self.vocab[signature] = self.next_id
                self.next_id += 1
            
            symbol_sequence.append(self.vocab[signature])
            
        return np.array(symbol_sequence)


def train_discrete_hmm(X_seq, y, n_states=2, n_symbols=None):
    print(f"--- Training Discrete HMM (MLE) with {n_symbols} symbols ---")
    
    start_prob = np.zeros(n_states)
    start_prob[0] = np.mean(y == 0)
    start_prob[1] = np.mean(y == 1)
    
    trans_mat = np.zeros((n_states, n_states))
    for t in range(len(y) - 1):
        curr_state = int(y[t])
        next_state = int(y[t+1])
        trans_mat[curr_state, next_state] += 1
        
    trans_mat = (trans_mat + 1e-6) / (trans_mat + 1e-6).sum(axis=1, keepdims=True)
    emission_prob = np.zeros((n_states, n_symbols))
    
    for t in range(len(y)):
        state = int(y[t])
        symbol = int(X_seq[t])
        if symbol < n_symbols: 
            emission_prob[state, symbol] += 1
        
    emission_prob = (emission_prob + 1e-6) / (emission_prob + 1e-6).sum(axis=1, keepdims=True)
    

    model = hmm.CategoricalHMM(n_components=n_states, init_params="")
    model.startprob_ = start_prob
    model.transmat_ = trans_mat
    model.emissionprob_ = emission_prob
        
    return model

def main():
    print("Loading ARFF file...")
    try:
        X_df, y = load_arff('EEG Eye State.arff')
    except FileNotFoundError:
        print("Error: EEG Eye State.arff not found. Please make sure the file is in this folder.")
        return

    print("Cleaning outliers using preprocessing.py...")
    X_clean = remove_outliers(X_df, method="replace")

    # Split first, then discretize (prevents data leakage)
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = train_validation_test_split(
        X_clean, y, val_size=0.2, test_size=0.2, random_state=42
    )
    
    # Standardize before discretization
    X_train_scaled, scaler = standardize_features(X_train_raw)
    X_test_scaled, _ = standardize_features(X_test_raw, scaler)
    
    # Use UNIFORM bucketizing (equal-width bins) - this is traditional bucketizing
    print(f"Bucketizing data into {BINS_VISIBLE_HMM} bins using uniform (equal-width) bins...")
    disc = DiscretizerWrapper(n_bins=BINS_VISIBLE_HMM, strategy=BUCKETIZE_STRATEGY)
    X_train_binned = disc.fit_transform(X_train_scaled)
    X_test_binned = disc.transform(X_test_scaled)

    print("Mapping 14 channels to unique symbol IDs...")
    mapper = SymbolMapper()
    X_train_sequence = mapper.transform(X_train_binned)
    X_test_sequence = mapper.transform(X_test_binned)
    
    VOCAB_SIZE = mapper.next_id
    print(f"Total Unique EEG Patterns Found: {VOCAB_SIZE}")

    X_train_seq = X_train_sequence
    X_test_seq = X_test_sequence
    y_train = y_train.values
    y_test = y_test.values

    model = train_discrete_hmm(X_train_seq, y_train, n_states=2, n_symbols=VOCAB_SIZE)
    
    print("Predicting on Test Set...")
    try:
        y_pred = model.predict(X_test_seq.reshape(-1, 1))
        acc = np.mean(y_pred == y_test)
        print(f"Accuracy: {acc * 100:.2f}%")
        
        print("\n--- Sanity Checks ---")
        print(f"Transition Matrix:\n{model.transmat_}")
        print(f"Emission Matrix Shape: {model.emissionprob_.shape}")
        
    except ValueError as e:
        print(f"Prediction Error: {e}")
        print("This usually happens if the Test Set contains a symbol that wasn't in the Train Set.")
        print("Try increasing your training set size or reducing N_BINS.")

if __name__ == "__main__":
    main()