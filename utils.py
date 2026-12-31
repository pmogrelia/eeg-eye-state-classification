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


def plot_eeg_eye_state_data(eye_state: pd.Series, eeg_data: pd.DataFrame, plot_cols: int, title: str):
	plot_rows = math.ceil(eeg_data.shape[1] / plot_cols)
	print(plot_rows, plot_cols)

	fig, axes = plt.subplots(plot_rows, plot_cols, figsize=(plot_cols * 10, plot_rows * 3))
	fig.suptitle(title, fontsize=16, fontweight='bold')
	axes = axes.flatten()

	for i, col in enumerate(eeg_data.columns):
		ax1 = axes[i]
		ax2 = ax1.twinx()

		line_eeg, = ax2.plot(eeg_data[col], color='red', label=col, alpha=0.5)
		line_eye, = ax1.plot(eye_state, color='blue', label='Eye State', linewidth=2,)

		ax1.set_ylim(-0.2, 1.2)
		ax1.set_ylabel("Eye State")

		ax2.set_ylabel(col)
		eeg_range = eeg_data[col].max() - eeg_data[col].min() 
		ax2.set_ylim(eeg_data[col].min() - eeg_range * 0.2, eeg_data[col].max() + eeg_range * 0.2)

		ax1.set_title(f"Eye State vs. {col} Channel")

		lines = [line_eye, line_eeg]
		labels = [l.get_label() for l in lines]
		ax1.legend(lines, labels, loc='upper left', fontsize=8, bbox_to_anchor=(1.05, 1))

	plt.tight_layout()
	plt.show()
