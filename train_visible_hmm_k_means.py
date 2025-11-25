import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm

from utils import replace_outliers_with_median

class KMeansDiscretizer:
    def __init__(self, n_symbols=30):
        """
        Uses K-Means to find 'n_symbols' representative patterns (clusters)
        in the 14-dimensional EEG space.
        """
        self.n_symbols = n_symbols
        self.kmeans = MiniBatchKMeans(n_clusters=n_symbols, random_state=42, batch_size=256)
    
    def fit(self, X):
        self.kmeans.fit(X)
        return self
    
    def transform(self, X):
        return self.kmeans.predict(X)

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
        data, meta = arff.loadarff('EEG Eye State.arff')
        df = pd.DataFrame(data)
    except FileNotFoundError:
        print("Error: EEG_Eye_State.arff not found.")
        return

    X_raw = df.iloc[:, :-1] 
    y = np.array([int(x.decode('utf-8')) for x in df.iloc[:, -1].values])

    print("Cleaning outliers...")
    X_clean = replace_outliers_with_median(X_raw)

    print("Scaling data for K-Means...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    split_idx = int(len(y) * 0.8)
    X_train_cont = X_scaled[:split_idx]
    X_test_cont = X_scaled[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]

    N_SYMBOLS = 10 
    print(f"Clustering data into {N_SYMBOLS} discrete patterns...")
    
    vq = KMeansDiscretizer(n_symbols=N_SYMBOLS)
    vq.fit(X_train_cont)
    
    X_train_seq = vq.transform(X_train_cont)
    X_test_seq = vq.transform(X_test_cont)

    model = train_discrete_hmm_mle(X_train_seq, y_train, n_states=2, n_symbols=N_SYMBOLS)

    print("Predicting on Test Set...")
    y_pred = model.predict(X_test_seq.reshape(-1, 1))
    
    acc = np.mean(y_pred == y_test)
    print(f"Accuracy: {acc * 100:.2f}%")
    
    print("\nTransition Matrix:")
    print(model.transmat_)

if __name__ == "__main__":
    main()