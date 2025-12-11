import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

from utils import eeg_groups
from preprocessing import (
    load_arff, 
    train_validation_test_split, 
    standardize_features, 
    DiscretizerWrapper, 
    remove_outliers,
    BINS_CATEGORICAL_NB,
    STANDARD_STRATEGY
)

class SimpleMarkovModel:
    """
    A simplified HMM (Markov Chain) that learns transition probabilities 
    between discretized bins.
    """
    def __init__(self, n_bins):
        self.n_bins = n_bins
        self.transitions = np.ones((n_bins, n_bins)) 
        
    def train(self, sequence):
        """
        Learns transitions from a 1D sequence of discretized values.
        sequence: array of integers [0, 1, 2, 0, ...]
        """
        for t in range(len(sequence) - 1):
            curr_state = sequence[t]
            next_state = sequence[t+1]
            self.transitions[curr_state, next_state] += 1
            
        row_sums = self.transitions.sum(axis=1, keepdims=True)
        self.probs = self.transitions / row_sums
        
        self.log_probs = np.log(self.probs)

    def score_step(self, curr_state, next_state):
        """Returns log probability of specific transition"""
        return self.log_probs[curr_state, next_state]

class HMMClassifier:
    """
    Wraps multiple Markov Models (one per channel, per class) to classify Eye State.
    """
    def __init__(self, n_bins):
        self.n_bins = n_bins
        self.models_open = []  
        self.models_closed = [] 
        
    def fit(self, X, y):
        n_channels = X.shape[1]
        self.models_open = [SimpleMarkovModel(self.n_bins) for _ in range(n_channels)]
        self.models_closed = [SimpleMarkovModel(self.n_bins) for _ in range(n_channels)]
        
        X_open = X[y == 0]
        X_closed = X[y == 1]
        
        for ch in range(n_channels):
            seq_open = X_open[:, ch]
            seq_closed = X_closed[:, ch]
            
            self.models_open[ch].train(seq_open)
            self.models_closed[ch].train(seq_closed)
            
    def predict(self, X):
        """
        Predicts class for each time step based on previous time step.
        """
        n_samples, n_channels = X.shape
        predictions = np.zeros(n_samples)
        
        predictions[0] = 0 
        
        for t in range(1, n_samples):
            log_likelihood_open = 0
            log_likelihood_closed = 0
            
            for ch in range(n_channels):
                prev_val = X[t-1, ch]
                curr_val = X[t, ch]
                
                log_likelihood_open += self.models_open[ch].score_step(prev_val, curr_val)
                log_likelihood_closed += self.models_closed[ch].score_step(prev_val, curr_val)
            
            if log_likelihood_closed > log_likelihood_open:
                predictions[t] = 1
            else:
                predictions[t] = 0
                
        return predictions

def evaluate_channel_group(group_name, channels, X_train, y_train, X_test, y_test):
    """
    Trains HMM using ONLY the specific subset of channels.
    """
    X_train_sub = X_train[channels].copy()
    X_test_sub = X_test[channels].copy()
    
    disc = DiscretizerWrapper(n_bins=BINS_CATEGORICAL_NB, strategy=STANDARD_STRATEGY)
    X_train_disc = disc.fit_transform(X_train_sub)
    X_test_disc = disc.transform(X_test_sub)
    
    if hasattr(X_train_disc, "values"): X_train_disc = X_train_disc.values
    if hasattr(X_test_disc, "values"): X_test_disc = X_test_disc.values
    
    model = HMMClassifier(n_bins=BINS_CATEGORICAL_NB)
    model.fit(X_train_disc, y_train)
    
    preds = model.predict(X_test_disc)
    acc = accuracy_score(y_test, preds)
    
    return acc

def run_comparison_and_plot():
    print("Loading data...")
    X, y = load_arff('EEG Eye State.arff')
    X = remove_outliers(X, method="replace")
    
    try:
        X_train, _, X_test, y_train, _, y_test = train_validation_test_split(
            X, y, val_size=0.2, test_size=0.2, random_state=42, shuffle=False
        )
    except TypeError:
        print("Warning: Your split function might not support 'shuffle=False'.")
        print("For HMMs to work, ensure training data remains in chronological order.")
        X_train, _, X_test, y_train, _, y_test = train_validation_test_split(
            X, y, val_size=0.2, test_size=0.2, random_state=42
        )

    X_train, scaler = standardize_features(X_train)
    X_test, _ = standardize_features(X_test, scaler)
    
    print("Running HMM channel comparison analysis...")
    results = {}
    
    for group_name, channel_list in eeg_groups.items():
        try:
            print(f"Testing {group_name}...")
            acc = evaluate_channel_group(
                group_name, channel_list, X_train, y_train, X_test, y_test
            )
            results[group_name] = acc
            print(f"   > Accuracy: {acc:.4f}")
        except KeyError:
            print(f"Skipping {group_name}: Channels not found.")

    if not results:
        print("No results generated. Check channel names.")
        return

    df_res = pd.DataFrame(list(results.items()), columns=['Region', 'Accuracy'])
    df_res = df_res.sort_values(by='Accuracy', ascending=False)
    df_res = df_res.set_index('Region')

    
    plt.figure(figsize=(10, 12))
    
    ax = sns.heatmap(df_res, 
                annot=True, 
                cmap='RdYlGn', 
                fmt='.2%',
                annot_kws={"size": 16, "weight": "bold"}, 
                cbar_kws={'label': 'HMM Accuracy'},
                linewidths=2,
                linecolor='white')

    plt.title('Predictive Power by Brain Region (HMM)', fontsize=24, weight='bold', pad=20)
    plt.ylabel('EEG Channel Group', fontsize=18, labelpad=15)
    plt.xlabel('Metric', fontsize=18, labelpad=15)
    
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14, rotation=0)

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label('HMM Accuracy', size=16, weight='bold')

    plt.tight_layout()
    
    print("\nGenerating heatmap...")
    plt.show()

if __name__ == "__main__":
    run_comparison_and_plot()