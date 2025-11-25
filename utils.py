import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math
from typing import Dict

# could be incorrect
eeg_groups = {
	"prefrontal" : ["AF3", "AF4"],
	"frontal" : ["F7", "F3", "F4", "F8"],
	"temporal" : ["T7", "T8"],
	"central" : ["FC5", "FC6"], 
	"parietal" : ["P7", "P8"],
	"occipital": ["O1", "O2"]
}

def count_outliers(df: pd.DataFrame):
	Q1 = df.quantile(0.25)
	Q3 = df.quantile(0.75)
	IQR = Q3 - Q1
	outlier_mask = (df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))
	return outlier_mask.sum()

def remove_outliers(df: pd.DataFrame, method: str = "replace", iqr_multiplier: float = 1.5):
	Q1 = df.quantile(0.25)
	Q3 = df.quantile(0.75)
	IQR = Q3 - Q1
	lower_bound = Q1 - iqr_multiplier * IQR
	upper_bound = Q3 + iqr_multiplier * IQR
	if method == "replace":
		medians = df.quantile(0.5)
		outlier_mask = (df < lower_bound) | (df > upper_bound)
		return df.mask(outlier_mask, medians, axis=1)
	elif method == "remove":
		mask = ((df >= lower_bound) & (df <= upper_bound)).all(axis=1)
		return df[mask].copy()
	else:
		raise ValueError(f"Unknown method: {method}")

def bucketize(df: pd.DataFrame, n: int):
	bucketized_df = df.copy()
	for col in df.columns:
		bucketized_df[col] = pd.cut(df[col], bins=n, labels=False)
	return bucketized_df


def plot_eeg_eye_state_data(eye_state: pd.Series, eeg_data: pd.DataFrame, plot_cols: int):
	plot_rows = math.ceil(eeg_data.shape[1] / plot_cols)

	fig, axes = plt.subplots(plot_rows, plot_cols, figsize=(22, 8))
	axes = axes.flatten()

	for i, col in enumerate(eeg_data.columns):
		ax1 = axes[i]
		ax2 = ax1.twinx()

		line_eye, = ax1.plot(eye_state, color='blue', label='Eye State')
		line_eeg, = ax2.plot(eeg_data[col], color='red', label=col)

		ax1.set_ylim(0, 1)
		ax1.set_ylabel("Eye State")

		ax2.set_ylabel(col)
		ax2.set_ylim(eeg_data[col].min(), eeg_data[col].max())

		ax1.set_title(f"Eye State vs. {col} Channel")

		lines = [line_eye, line_eeg]
		labels = [l.get_label() for l in lines]
		ax1.legend(lines, labels, loc='upper left', fontsize=8)

	plt.tight_layout()
	plt.show()


def compare_naive_bayes_models(
	arff_path: str = "EEG Eye State.arff",
	verbose: bool = True,
) -> Dict[str, Dict]:
	# Compare Categorical NB vs Gaussian NB performance
	from naive_bayes import naive_bayes
	from gaussian_nb import evaluate_gaussian_nb
	
	results = {}
	
	print("=" * 80)
	print("NAIVE BAYES MODEL COMPARISON")
	print("=" * 80)
	
	# Run Categorical NB
	print("\nRunning Categorical Naive Bayes (with discretization)...")
	cat_results = naive_bayes(arff_path)
	results['categorical'] = cat_results
	
	# Run Gaussian NB
	print("\nRunning Gaussian Naive Bayes (continuous features)...")
	gauss_results = evaluate_gaussian_nb(arff_path)
	results['gaussian'] = gauss_results
	
	if verbose:
		print("\n" + "=" * 80)
		print("RESULTS SUMMARY")
		print("=" * 80)
		
		print("\nCategorical Naive Bayes:")
		print(f"  Test Accuracy:    {cat_results['test_accuracy']:.4f} ({cat_results['test_accuracy']*100:.2f}%)")
		print(f"  Best Bins:        {cat_results['best_bins']}")
		print(f"  Selected Features: {len(cat_results['selected_features'])}")
		print(f"  Top Features:     {cat_results['selected_features'][:5]}")
		
		print("\nGaussian Naive Bayes:")
		print(f"  Test Accuracy:    {gauss_results['test_accuracy']:.4f} ({gauss_results['test_accuracy']*100:.2f}%)")
		print(f"  Var Smoothing:    {gauss_results['best_var_smoothing']:.2e}")
		print(f"  Num Features:     {gauss_results['num_features']}")
		print(f"  Top 5 Features:   {[f for f, _ in gauss_results['feature_ranking'][:5]]}")
		
		# Determine winner
		print("\n" + "-" * 80)
		if cat_results['test_accuracy'] > gauss_results['test_accuracy']:
			diff = (cat_results['test_accuracy'] - gauss_results['test_accuracy']) * 100
			print(f"Winner: Categorical NB (+{diff:.2f}%)")
		elif gauss_results['test_accuracy'] > cat_results['test_accuracy']:
			diff = (gauss_results['test_accuracy'] - cat_results['test_accuracy']) * 100
			print(f"Winner: Gaussian NB (+{diff:.2f}%)")
		else:
			print("Result: Tie")
		print("=" * 80)
	
	return results
