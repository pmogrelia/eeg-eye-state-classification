import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from preprocessing import (
    load_arff, remove_outliers, train_validation_test_split, 
    standardize_features
)


def evaluate_regression_as_classifier(y_true, y_pred):
    """
    Convert regression predictions to binary classification.
    Threshold at 0.5 to classify as 0 (closed) or 1 (open).
    """
    y_pred_binary = (y_pred >= 0.5).astype(int)
    accuracy = accuracy_score(y_true, y_pred_binary)
    mse = mean_squared_error(y_true, y_pred)
    return accuracy, mse


def train_linear_regression(X_train, y_train):
    """Train standard linear regression model."""
    print("\nTraining Linear Regression...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("  Training complete!")
    return model


def main():
    RANDOM_STATE = 42
    
    print("="*60)
    print("Linear Regression for EEG Eye State Classification")
    print("="*60)
    
    # Load data
    print("\n" + "-"*60)
    print("Loading data...")
    X, y = load_arff('EEG Eye State.arff')
    print(f"  Loaded {len(X)} samples with {len(X.columns)} EEG channels")
    
    # Remove outliers
    X_clean = remove_outliers(X, method="replace")
    
    # Split data (same split as other models)
    print("\nSplitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = train_validation_test_split(
        X_clean, y, val_size=0.2, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_train)}")
    print(f"  Validation: {len(X_val)}")
    print(f"  Test: {len(X_test)}")
    
    # Standardize features (no discretization needed for regression)
    print("\nStandardizing features...")
    X_train_scaled, scaler = standardize_features(X_train)
    X_val_scaled, _ = standardize_features(X_val, scaler)
    X_test_scaled, _ = standardize_features(X_test, scaler)
    print("  Standardization complete!")
    
    # Combine train and validation for final training
    X_trainval = pd.concat([X_train_scaled, X_val_scaled])
    y_trainval = pd.concat([y_train, y_val])
    
    # ========================================
    # 1. Standard Linear Regression
    # ========================================
    print("\n" + "="*60)
    print("STANDARD LINEAR REGRESSION")
    print("="*60)
    
    lr_model = train_linear_regression(X_train_scaled, y_train)
    
    # Validate
    y_val_pred = lr_model.predict(X_val_scaled)
    val_acc, val_mse = evaluate_regression_as_classifier(y_val.values, y_val_pred)
    print(f"\nValidation Results:")
    print(f"  Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
    print(f"  MSE: {val_mse:.4f}")
    
    # Test with combined train+val
    lr_model_final = train_linear_regression(X_trainval, y_trainval)
    y_test_pred = lr_model_final.predict(X_test_scaled)
    test_acc, test_mse = evaluate_regression_as_classifier(y_test.values, y_test_pred)
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  MSE: {test_mse:.4f}")
    
    # ========================================
    # Final Summary
    # ========================================
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"Linear Regression Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Linear Regression Test MSE: {test_mse:.4f}")
    print("="*60)
    
    return {
        'lr_model': lr_model_final,
        'test_accuracy': test_acc,
        'test_mse': test_mse
    }


if __name__ == "__main__":
    results = main()
