# EEG Eye State Classification

Predicting eye state (open/closed) from EEG brain signals using probabilistic models: Naive Bayes and Hidden Markov Models.

## Performance (Test Accuracy)

| Model | Bins | Accuracy |
|-------|------|----------|
| **Visible HMM** | 2 | 68.89% |
| **Categorical NB** | 15 | 67.16% |
| **Hidden HMM** | 25 | 55.14% |

*Bin counts optimized using gradient descent tuning*

## Models

### Categorical Naive Bayes (`naive_bayes.py`)
- Discretizes continuous EEG features into bins
- Assumes feature independence given eye state
- Best with 15 bins using k-means discretization

### Visible HMM (`train_visible_hmm_k_means.py`)
- Eye state is **visible** (known during training)
- Models temporal transitions between eye states
- Learns emission probabilities P(EEG pattern | eye state)
- Best with 2 bins (coarse discretization captures key patterns)

### Hidden HMM (`hiddenhmm.py`)
- Eye state is **hidden** (unsupervised learning)
- Learns to cluster EEG patterns into 2 states
- Uses Viterbi algorithm to decode hidden eye states
- Auto-flips predictions if accuracy < 50% (arbitrary label assignment)

## Files

### Core Models
- `naive_bayes.py` - Categorical Naive Bayes classifier
- `train_visible_hmm_k_means.py` - Visible HMM with k-means discretization
- `hiddenhmm.py` - Hidden HMM for unsupervised eye state prediction

### Infrastructure
- `preprocessing.py` - Centralized preprocessing pipeline & per-model bin configs
- `tune_bins.py` - Gradient descent bin optimization for each model
- `utils.py` - Visualization and comparison tools

### Configuration
Per-model bin counts in `preprocessing.py`:
```python
BINS_CATEGORICAL_NB = 15
BINS_VISIBLE_HMM = 2
BINS_HIDDEN_HMM = 25
STANDARD_STRATEGY = "kmeans"
```

## Key Functions

### preprocessing.py
- `load_arff()` - Load dataset
- `train_validation_test_split()` - Split data (60/20/20)
- `standardize_features()` - Z-score normalization
- `DiscretizerWrapper` - K-means or quantile binning
- `remove_outliers()` - Replace outliers with median

### tune_bins.py
- `tune_bins()` - Gradient descent optimization
  1. Coarse search (2, 5, 10, 15, 20, 25, 30, 40, 50 bins)
  2. Fine-tuning with adaptive step size
  3. Local exhaustive search ±3 bins

### hiddenhmm.py
- `rows_to_symbols()` - Convert discretized rows to symbol IDs
- `train_hidden_hmm()` - Train CategoricalHMM with 2 hidden states
- `predict_eye_state()` - Viterbi decoding
- `align_predictions()` - Fix arbitrary label assignment

## Usage

```bash
# Tune bin counts for all models
python tune_bins.py

# Run individual models
python naive_bayes.py
python train_visible_hmm_k_means.py
python hiddenhmm.py
```
