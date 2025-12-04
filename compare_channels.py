import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score

# Import your existing tools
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

def evaluate_channel_group(group_name, channels, X_train, y_train, X_test, y_test):
    """
    Trains a model using ONLY the specific subset of channels.
    """
    # 1. Subset the data to only these columns
    X_train_sub = X_train[channels].copy()
    X_test_sub = X_test[channels].copy()
    
    # 2. Discretize (Preprocessing)
    disc = DiscretizerWrapper(n_bins=BINS_CATEGORICAL_NB, strategy=STANDARD_STRATEGY)
    X_train_disc = disc.fit_transform(X_train_sub)
    X_test_disc = disc.transform(X_test_sub)
    
    # 3. Train Model
    model = CategoricalNB()
    model.fit(X_train_disc, y_train)
    
    # 4. Predict & Calculate Accuracy
    preds = model.predict(X_test_disc)
    acc = accuracy_score(y_test, preds)
    
    return acc

def run_comparison_and_plot():
    # --- 1. Load and Prepare Data ---
    print("Loading data...")
    X, y = load_arff('EEG Eye State.arff')
    X = remove_outliers(X, method="replace")
    
    # Split
    X_train, _, X_test, y_train, _, y_test = train_validation_test_split(
        X, y, val_size=0.2, test_size=0.2, random_state=42
    )
    
    # Standardize
    X_train, scaler = standardize_features(X_train)
    X_test, _ = standardize_features(X_test, scaler)
    
    # --- 2. Run Analysis Loop ---
    print("Running channel comparison analysis...")
    results = {}
    
    for group_name, channel_list in eeg_groups.items():
        try:
            acc = evaluate_channel_group(
                group_name, channel_list, X_train, y_train, X_test, y_test
            )
            # Store accuracy (0.0 to 1.0)
            results[group_name] = acc
        except KeyError:
            print(f"Skipping {group_name}: Channels not found.")

    # --- 3. Format Data for Heatmap ---
    # Convert dictionary to DataFrame
    df_res = pd.DataFrame(list(results.items()), columns=['Region', 'Accuracy'])
    
    # Sort by Accuracy so the best regions are at the top
    df_res = df_res.sort_values(by='Accuracy', ascending=False)
    
    # Set index to Region so the heatmap labels the rows correctly
    df_res = df_res.set_index('Region')

    # --- 4. Generate Heatmap ---
    plt.figure(figsize=(8, 10))
    
    # We use a heatmap to visualize the single column of accuracy scores
    sns.heatmap(df_res, 
                annot=True,         # Show the numbers
                cmap='RdYlGn',      # Red = Bad, Green = Good
                fmt='.2%',          # Format as percentage (e.g. 95.00%)
                cbar_kws={'label': 'Model Accuracy'},
                linewidths=1,
                linecolor='white')

    plt.title('Predictive Power by Brain Region\n(Higher is Better)', fontsize=14)
    plt.ylabel('EEG Channel Group', fontsize=12)
    plt.tight_layout()
    
    print("\nGenerating heatmap...")
    plt.show()

if __name__ == "__main__":
    run_comparison_and_plot()