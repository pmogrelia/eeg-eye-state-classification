import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math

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

def replace_outliers_with_median(df: pd.DataFrame):
	Q1 = df.quantile(0.25)
	Q3 = df.quantile(0.75)
	IQR = Q3 - Q1
	outlier_mask = (df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))
	medians = df.quantile(0.5)
	return df.mask(outlier_mask, medians, axis=1)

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