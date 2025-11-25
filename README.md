# EEG Eye State - Naive Bayes

Predicting eye state (open/closed) from EEG brain signals using Naive Bayes classifiers.

## Performance

- **Categorical NB:** 70% accuracy
- **Gaussian NB:** 63% accuracy

## Files

- `preprocessing.py` - Data loading, cleaning, feature engineering
- `naive_bayes.py` - Categorical Naive Bayes (with binning)
- `gaussian_nb.py` - Gaussian Naive Bayes (continuous)
- `utils.py` - Visualization and comparison tools

## Key Functions

### preprocessing.py
- `load_arff()` - Load dataset
- `train_validation_test_split()` - Split data
- `create_statistical_features()` - Global statistics
- `standardize_features()` - Normalize data
- `DiscretizerWrapper` - Bin continuous values

### naive_bayes.py
- `train_categorical_nb()` - Train model
- `tune_bin_count()` - Find optimal bins
- `rank_features_mutual_info()` - Feature importance
- `naive_bayes()` - Full pipeline

### gaussian_nb.py
- `train_gaussian_nb()` - Train model
- `tune_var_smoothing()` - Optimize smoothing
- `evaluate_gaussian_nb()` - Full pipeline

### utils.py
- `compare_naive_bayes_models()` - Compare Categorical vs Gaussian
- `plot_eeg_eye_state_data()` - Visualize signals
- `bucketize()` - Discretize data
- `count_outliers()` - Check data quality
- `remove_outliers()` - Clean noisy readings
