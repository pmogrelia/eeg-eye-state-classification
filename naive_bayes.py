from __future__ import annotations

from typing import Iterable, List, Tuple, Dict

import pandas as pd
import numpy as np

from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import mutual_info_classif

from preprocessing import (
    load_arff, train_validation_test_split, DiscretizerWrapper, 
    standardize_features, create_statistical_features
)
from utils import remove_outliers


def train_categorical_nb(X_train: pd.DataFrame, y_train: pd.Series) -> CategoricalNB:
    # Train Categorical Naive Bayes on discretized features
    model = CategoricalNB()
    model.fit(X_train, y_train)
    return model


def evaluate_accuracy(model: CategoricalNB, X: pd.DataFrame, y: pd.Series) -> float:
    # Compute accuracy for given model and data
    preds = model.predict(X)
    return accuracy_score(y, preds)


def tune_bin_count(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    bin_options: Iterable[int] = (4, 6, 8, 10, 12, 16),
    strategy: str = "uniform",
) -> Tuple[int, Dict[int, float]]:
    # Grid search over number of bins using validation accuracy
    results: Dict[int, float] = {}
    best_bins = None
    best_acc = -np.inf
    for b in bin_options:
        disc = DiscretizerWrapper(n_bins=b, strategy=strategy)
        X_tr_disc = disc.fit_transform(X_train)
        X_val_disc = disc.transform(X_val)
        model = train_categorical_nb(X_tr_disc, y_train)
        acc = evaluate_accuracy(model, X_val_disc, y_val)
        results[b] = acc
        if acc > best_acc:
            best_acc = acc
            best_bins = b
    return best_bins, results


def rank_features_mutual_info(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    discrete: bool = False,
) -> List[Tuple[str, float]]:
    # Rank features by mutual information with label (descending order)
    scores = mutual_info_classif(X_train, y_train, discrete_features=discrete)
    ranking = sorted(zip(X_train.columns, scores), key=lambda t: t[1], reverse=True)
    return ranking


def evaluate_topk_feature_subsets(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    ranked_features: List[Tuple[str, float]],
    k_values: Iterable[int] = (4, 6, 8, 10, 12, 14),
    n_bins: int = 8,
    strategy: str = "uniform",
) -> Dict[int, float]:
    # Evaluate accuracy using top-k features from ranking
    results: Dict[int, float] = {}
    for k in k_values:
        subset = [f for f, _ in ranked_features[:k]]
        disc = DiscretizerWrapper(n_bins=n_bins, strategy=strategy)
        X_tr_sub = disc.fit_transform(X_train[subset])
        X_val_sub = disc.transform(X_val[subset])
        model = train_categorical_nb(X_tr_sub, y_train)
        acc = evaluate_accuracy(model, X_val_sub, y_val)
        results[k] = acc
    return results


def naive_bayes(
    arff_path: str,
    val_size: float = 0.2,
    test_size: float = 0.2,
    bin_options: Iterable[int] = (4, 6, 8, 10, 12, 16, 20, 24),
    bin_strategy: str = "kmeans",
    k_values: Iterable[int] = (4, 6, 8, 10, 12, 14, 16, 18, 20),
    random_state: int | None = 42,
    remove_outliers_method: str | None = "replace",
    use_standardization: bool = True,
    use_statistical_features: bool = False,
) -> Dict[str, object]:
    # Full Categorical NB pipeline: load, clean, tune, train, evaluate
    X, y = load_arff(arff_path)
    
    # Remove outliers before splitting
    if remove_outliers_method:
        X = remove_outliers(X, method=remove_outliers_method)
        # Realign y if rows were removed
        if len(X) < len(y):
            y = y.iloc[X.index]
    
    # Create statistical features if enabled
    if use_statistical_features:
        X = create_statistical_features(X)
    
    X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
        X, y, val_size=val_size, test_size=test_size, random_state=random_state
    )
    
    # Standardize before discretization if enabled
    scaler = None
    if use_standardization:
        X_train, scaler = standardize_features(X_train)
        X_val, _ = standardize_features(X_val, scaler)
        X_test, _ = standardize_features(X_test, scaler)
    best_bins, bin_results = tune_bin_count(
        X_train, y_train, X_val, y_val, bin_options=bin_options, strategy=bin_strategy
    )
    # Use best bin count to discretize full train/val for feature ranking
    disc_for_ranking = DiscretizerWrapper(n_bins=best_bins, strategy=bin_strategy)
    X_train_disc = disc_for_ranking.fit_transform(X_train)
    feature_ranking = rank_features_mutual_info(X_train_disc, y_train, discrete=True)
    subset_results = evaluate_topk_feature_subsets(
        X_train, y_train, X_val, y_val, feature_ranking, k_values=k_values, n_bins=best_bins, strategy=bin_strategy
    )
    # Choose best k (if multiple share same accuracy, pick smallest for simplicity)
    best_k = sorted(subset_results.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    final_features = [f for f, _ in feature_ranking[:best_k]]
    
    # Fit discretizer on train+val combined, then transform test
    disc_final = DiscretizerWrapper(n_bins=best_bins, strategy=bin_strategy)
    X_train_val_final = pd.concat([X_train[final_features], X_val[final_features]])
    y_train_val = pd.concat([y_train, y_val])
    X_train_val_disc = disc_final.fit_transform(X_train_val_final)
    X_test_final = disc_final.transform(X_test[final_features])
    
    final_model = train_categorical_nb(X_train_val_disc, y_train_val)
    test_accuracy = evaluate_accuracy(final_model, X_test_final, y_test)
    return {
        "best_bins": best_bins,
        "bin_results": bin_results,
        "feature_ranking": feature_ranking,
        "subset_results": subset_results,
        "selected_features": final_features,
        "final_model": final_model,
        "test_accuracy": test_accuracy,
    }


if __name__ == "__main__":
    # Example quick run (adjust path as needed):
    path = "EEG Eye State.arff"
    results = naive_bayes(path)
    print("Best bin count:", results["best_bins"])
    print("Bin search results:", results["bin_results"])  # may be large
    print("Top 5 features:", results["feature_ranking"][:5])
    print("Subset evaluation:", results["subset_results"])
    print("Selected features:", results["selected_features"])
    print("Test accuracy:", results["test_accuracy"])