from __future__ import annotations

from typing import Tuple, Literal

import pandas as pd
import numpy as np
from scipy.io import arff
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.model_selection import train_test_split


def load_arff(path: str) -> Tuple[pd.DataFrame, pd.Series]:
    # Load ARFF file and separate features/labels
    data, meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    # meta.names gives order; last attribute assumed label named 'eyeDetection'
    if 'eyeDetection' not in df.columns:
        raise ValueError("Expected 'eyeDetection' column in ARFF file.")
    # Convert bytes to int for the label (arff loader returns bytes for nominal values)
    y = df['eyeDetection'].apply(lambda b: int(b))
    X = df.drop(columns=['eyeDetection']).astype(float)
    return X, y


def train_validation_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int | None = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    # Create stratified train/val/test splits (test first, then val from remaining)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    adjusted_val_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=adjusted_val_size, stratify=y_train_val, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def standardize_features(X: pd.DataFrame, scaler=None) -> Tuple[pd.DataFrame, StandardScaler]:
    # Standardize to zero mean and unit variance
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.values)
    else:
        X_scaled = scaler.transform(X.values)
    
    return pd.DataFrame(X_scaled, columns=X.columns, index=X.index), scaler


def create_statistical_features(X: pd.DataFrame) -> pd.DataFrame:
    # Create statistical aggregation features across channels
    X_new = X.copy()
    
    # Only compute on original EEG channels (not derived features)
    eeg_cols = [col for col in X.columns if '_' not in col]
    
    if len(eeg_cols) > 0:
        X_eeg = X[eeg_cols]
        
        # Global statistics
        X_new['mean_activation'] = X_eeg.mean(axis=1)
        X_new['std_activation'] = X_eeg.std(axis=1)
        X_new['max_activation'] = X_eeg.max(axis=1)
        X_new['min_activation'] = X_eeg.min(axis=1)
        X_new['range_activation'] = X_new['max_activation'] - X_new['min_activation']
    
    return X_new


class DiscretizerWrapper:
    # Prevents data leakage by fitting bin edges only on training data
    
    def __init__(self, n_bins: int, strategy: str = "uniform", encode: str = "ordinal"):
        self.n_bins = n_bins
        self.strategy = strategy
        self.encode = encode
        self.discretizer = None
        self.columns = None
    
    def fit(self, X: pd.DataFrame) -> 'DiscretizerWrapper':
        # Fit discretizer on training data (compute bin edges)
        self.columns = X.columns.tolist()
        self.discretizer = KBinsDiscretizer(
            n_bins=self.n_bins, 
            strategy=self.strategy, 
            encode=self.encode
        )
        self.discretizer.fit(X.values)
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Transform data using fitted bin edges
        if self.discretizer is None:
            raise ValueError("Must call fit() before transform()")
        X_disc = self.discretizer.transform(X.values)
        return pd.DataFrame(X_disc, columns=self.columns, index=X.index).astype(int)
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Fit and transform in one step (use only on training data)
        return self.fit(X).transform(X)
