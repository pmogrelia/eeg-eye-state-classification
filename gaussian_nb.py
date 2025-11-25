from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import mutual_info_classif

from preprocessing import (
    load_arff, train_validation_test_split, 
    standardize_features
)
from utils import remove_outliers


def train_gaussian_nb(X_train: pd.DataFrame, y_train: pd.Series, var_smoothing: float = 1e-9) -> GaussianNB:
    # Train Gaussian Naive Bayes on continuous features
    model = GaussianNB(var_smoothing=var_smoothing)
    model.fit(X_train, y_train)
    return model


def evaluate_accuracy(model: GaussianNB, X: pd.DataFrame, y: pd.Series) -> float:
    # Compute accuracy for given model and data
    preds = model.predict(X)
    return accuracy_score(y, preds)


def rank_features_mutual_info(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> list[Tuple[str, float]]:
    # Rank features by mutual information with label (descending order)
    scores = mutual_info_classif(X_train, y_train, discrete_features=False)
    ranking = sorted(zip(X_train.columns, scores), key=lambda t: t[1], reverse=True)
    return ranking


def tune_var_smoothing(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    smoothing_options: tuple = (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6),
) -> Tuple[float, Dict[float, float]]:
    # Grid search over variance smoothing parameter
    results: Dict[float, float] = {}
    best_smoothing = None
    best_acc = -np.inf
    
    for vs in smoothing_options:
        model = train_gaussian_nb(X_train, y_train, var_smoothing=vs)
        acc = evaluate_accuracy(model, X_val, y_val)
        results[vs] = acc
        if acc > best_acc:
            best_acc = acc
            best_smoothing = vs
    
    return best_smoothing, results


def evaluate_gaussian_nb(
    arff_path: str,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int | None = 42,
    remove_outliers_method: str | None = "replace",
    use_standardization: bool = True,
    tune_smoothing: bool = True,
) -> Dict[str, object]:
    # Full Gaussian NB pipeline: load, clean, tune, train, evaluate
    X, y = load_arff(arff_path)
    
    # Remove outliers before splitting
    if remove_outliers_method:
        X = remove_outliers(X, method=remove_outliers_method)
        if len(X) < len(y):
            y = y.iloc[X.index]
    
    X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
        X, y, val_size=val_size, test_size=test_size, random_state=random_state
    )
    
    # Standardize features (recommended for GaussianNB)
    scaler = None
    if use_standardization:
        X_train, scaler = standardize_features(X_train)
        X_val, _ = standardize_features(X_val, scaler)
        X_test, _ = standardize_features(X_test, scaler)
    
    # Tune var_smoothing parameter
    best_smoothing = 1e-9
    smoothing_results = {}
    if tune_smoothing:
        best_smoothing, smoothing_results = tune_var_smoothing(
            X_train, y_train, X_val, y_val
        )
    
    # Rank features
    feature_ranking = rank_features_mutual_info(X_train, y_train)
    
    # Train final model on train+val
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    final_model = train_gaussian_nb(X_train_val, y_train_val, var_smoothing=best_smoothing)
    
    # Evaluate on test set
    test_accuracy = evaluate_accuracy(final_model, X_test, y_test)
    
    return {
        "best_var_smoothing": best_smoothing,
        "smoothing_results": smoothing_results,
        "feature_ranking": feature_ranking,
        "final_model": final_model,
        "test_accuracy": test_accuracy,
        "num_features": len(X.columns),
    }


if __name__ == "__main__":
    # Example run
    path = "EEG Eye State.arff"
    results = evaluate_gaussian_nb(path)
    print("Best var_smoothing:", results["best_var_smoothing"])
    print("Smoothing search results:", results["smoothing_results"])
    print("Top 5 features:", results["feature_ranking"][:5])
    print(f"Number of features: {results['num_features']}")
    print(f"Test accuracy: {results['test_accuracy']:.4f}")
