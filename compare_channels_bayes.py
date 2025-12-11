import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.naive_bayes import CategoricalNB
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

def evaluate_channel_group(group_name, channels, X_train, y_train, X_test, y_test):
    """
    Trains a model using ONLY the specific subset of channels.
    """
    X_train_sub = X_train[channels].copy()
    X_test_sub = X_test[channels].copy()
    
    disc = DiscretizerWrapper(n_bins=BINS_CATEGORICAL_NB, strategy=STANDARD_STRATEGY)
    X_train_disc = disc.fit_transform(X_train_sub)
    X_test_disc = disc.transform(X_test_sub)
    
    model = CategoricalNB()
    model.fit(X_train_disc, y_train)
    
    preds = model.predict(X_test_disc)
    acc = accuracy_score(y_test, preds)
    
    return acc

def run_comparison_and_plot():
    print("Loading data...")
    X, y = load_arff('EEG Eye State.arff')
    X = remove_outliers(X, method="replace")
    
    X_train, _, X_test, y_train, _, y_test = train_validation_test_split(
        X, y, val_size=0.2, test_size=0.2, random_state=42
    )
    
    X_train, scaler = standardize_features(X_train)
    X_test, _ = standardize_features(X_test, scaler)
    
    print("Running channel comparison analysis...")
    results = {}
    
    for group_name, channel_list in eeg_groups.items():
        try:
            acc = evaluate_channel_group(
                group_name, channel_list, X_train, y_train, X_test, y_test
            )
            results[group_name] = acc
        except KeyError:
            print(f"Skipping {group_name}: Channels not found.")

    df_res = pd.DataFrame(list(results.items()), columns=['Region', 'Accuracy'])
    df_res = df_res.sort_values(by='Accuracy', ascending=False)
    df_res = df_res.set_index('Region')

    
    plt.figure(figsize=(10, 12))
    
    ax = sns.heatmap(df_res, 
                annot=True,         
                cmap='RdYlGn',      
                fmt='.2%',
                annot_kws={"size": 16, "weight": "bold"}, 
                cbar_kws={'label': 'Model Accuracy'},
                linewidths=2,       
                linecolor='white')

    plt.title('Predictive Power by Brain Region (Naive Bayes)', fontsize=24, weight='bold', pad=20)
    
    plt.ylabel('EEG Channel Group', fontsize=18, labelpad=15)
    

    plt.xlabel('Metric', fontsize=18, labelpad=15)

    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14, rotation=0)

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label('Model Accuracy', size=16, weight='bold') 

    plt.tight_layout()
    
    print("\nGenerating heatmap...")
    plt.show()

if __name__ == "__main__":
    run_comparison_and_plot()