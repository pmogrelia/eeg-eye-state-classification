import numpy as np
import pandas as pd
from hmmlearn import hmm

from preprocessing import (
    load_arff, remove_outliers, standardize_features, DiscretizerWrapper, 
    train_validation_test_split, BINS_VISIBLE_HMM, STANDARD_STRATEGY
)

def train_discrete_hmm_mle(X_seq, y, n_states=2, n_symbols=30):
    print(f"--- Training HMM (MLE) with {n_symbols} symbols ---")
    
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
        X_raw, y = load_arff('EEG Eye State.arff')
    except FileNotFoundError:
        print("Error: EEG Eye State.arff not found.")
        return

    y = y.values

    print("Cleaning outliers...")
    X_clean = remove_outliers(X_raw, method="replace")

    print("Scaling data for K-Means...")
    X_scaled, scaler = standardize_features(X_clean)

    # Use shared train/val/test split
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = train_validation_test_split(
        X_scaled, pd.Series(y), val_size=0.2, test_size=0.2, random_state=42
    )
    X_train_cont = X_train_df.values
    X_test_cont = X_test_df.values
    y_train = y_train.values
    y_test = y_test.values

    # Use shared bin configuration from preprocessing.py
    print(f"Discretizing data into {BINS_VISIBLE_HMM} bins using DiscretizerWrapper ({STANDARD_STRATEGY})...")
    
    disc = DiscretizerWrapper(n_bins=BINS_VISIBLE_HMM, strategy=STANDARD_STRATEGY)
    X_train_disc = disc.fit_transform(pd.DataFrame(X_train_cont, columns=X_scaled.columns))
    X_test_disc = disc.transform(pd.DataFrame(X_test_cont, columns=X_scaled.columns))
    
    # For HMM, we need a single symbol per row, so we'll hash the discretized row
    def rows_to_symbols(df):
        symbols = []
        vocab = {}
        next_id = 0
        for _, row in df.iterrows():
            sig = tuple(row.values.astype(int))
            if sig not in vocab:
                vocab[sig] = next_id
                next_id += 1
            symbols.append(vocab[sig])
        return np.array(symbols), len(vocab)
    
    X_train_seq, n_train_symbols = rows_to_symbols(X_train_disc)
    X_test_seq, _ = rows_to_symbols(X_test_disc)
    N_SYMBOLS = n_train_symbols

    model = train_discrete_hmm_mle(X_train_seq, y_train, n_states=2, n_symbols=N_SYMBOLS)

    print("Predicting on Test Set...")
    y_pred = model.predict(X_test_seq.reshape(-1, 1))
    
    acc = np.mean(y_pred == y_test)
    print(f"Accuracy: {acc * 100:.2f}%")
    
    print("\nTransition Matrix:")
    print(model.transmat_)

if __name__ == "__main__":
    main()