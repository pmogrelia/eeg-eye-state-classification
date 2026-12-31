from preprocessing import load_arff, remove_outliers, DiscretizerWrapper
import numpy as np
import pandas as pd
import torch
from pomegranate.hmm import DenseHMM
from pomegranate.distributions import Categorical
import matplotlib.pyplot as plt
from utils import eeg_groups
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif

def pre_process(X, n_bins=0):
	X = remove_outliers(X, method="replace")
	if n_bins > 0:
		discretizer = DiscretizerWrapper(n_bins, strategy="uniform")
		X = discretizer.fit_transform(X)
	# X = X.to_numpy()
	return X

def split_data(X, y, val_size=0.1, test_size=0.1):
	T = X.shape[0]
	train_end = int(T*(1-val_size-test_size))
	val_end = int(T*(1-test_size))

	X_train = X[:train_end]
	X_val = X[train_end:val_end]
	X_test = X[val_end:]

	y_train = y[:train_end]
	y_val = y[train_end:val_end]
	y_test = y[val_end:]

	return X_train, X_val, X_test, y_train, y_val, y_test

def get_emission_probs(X, Y):
	"""
	Calculates conditional probabilities P(E_i = e_i^t | S = s).
	Returns numpy arrays of shape (n_features, n_bins).
	"""

	n_features = X.shape[1]
	n_bins = X.max() + 1
		
	X_0 = X[Y == 0] # Open
	X_1 = X[Y == 1] # Closed

	# Laplace smoothing (1e-6)
	smooth_factor = 1e-6
	probs_0 = np.ones((n_features, n_bins)) * smooth_factor
	probs_1 = np.ones((n_features, n_bins)) * smooth_factor

	for i in range(n_features):
		# State 0
		col_0 = X_0[:, i].astype(int)
		counts_0 = np.bincount(col_0, minlength=n_bins)
		probs_0[i, :] += counts_0[:n_bins]
		
		# State 1
		col_1 = X_1[:, i].astype(int)
		counts_1 = np.bincount(col_1, minlength=n_bins)
		probs_1[i, :] += counts_1[:n_bins]

	# Normalize across bins (axis 1)
	probs_0 = probs_0 / probs_0.sum(axis=1, keepdims=True)
	probs_1 = probs_1 / probs_1.sum(axis=1, keepdims=True)

	return probs_0, probs_1

def get_transition_matrix(Y):
    trans = np.zeros((2, 2))
    for (s1, s2) in zip(Y[:-1], Y[1:]):
        trans[s1, s2] += 1
    
    trans = trans + 1e-6
    trans = trans / trans.sum(axis=1, keepdims=True)
    return torch.tensor(trans, dtype=torch.float32)

def get_start_probs(Y):
	starts = np.zeros(2)
	starts[1] = Y.mean()
	starts[0] = 1 - starts[1]
	return torch.tensor(starts, dtype=torch.float32)


def train(X_train, Y_train):
	X_train = X_train.to_numpy()
	Y_train = Y_train.to_numpy()
	probs_0_np, probs_1_np = get_emission_probs(X_train, Y_train)

	probs_0_tensor = torch.tensor(probs_0_np, dtype=torch.float32)
	probs_1_tensor = torch.tensor(probs_1_np, dtype=torch.float32)


	transitions = get_transition_matrix(Y_train)
	starts = get_start_probs(Y_train)


	emission_0 = Categorical(probs=probs_0_tensor)
	emission_1 = Categorical(probs=probs_1_tensor)

	model = DenseHMM(
		distributions=[emission_0, emission_1],
		edges=transitions,
		starts=starts,
		verbose=False
	)

	return model

def test(model, X, y):
	X = X.to_numpy()
	y = y.to_numpy()
	X_valid_tensor = torch.tensor(X, dtype=torch.int32).unsqueeze(0)
	pred_path = model.predict(X_valid_tensor)[0].numpy()
	accuracy = (pred_path == y).mean()
	return accuracy


def subset_examination(subsets: dict[str, list]):
	X, y = load_arff("EEG Eye State.arff")

	names = []
	test_accs = []
	for name, subset in subsets.items():
		X_subset = X[subset]
		best_model = None
		best_acc = 0
		best_bins = 0

		max_bins = 100
		bin_options = range(2, max_bins, 1)
		accuracies = []
		for n in bin_options:
			cleaned_X = pre_process(X_subset, n_bins=n)
			X_train, X_val, X_test, y_train, y_val, y_test = split_data(cleaned_X, y)
			model = train(X_train, y_train)
			acc = test(model, X_val, y_val)
			if acc > best_acc:
				best_acc = acc
				best_model = model
				best_bins = n
			accuracies.append(acc)

		cleaned_X = pre_process(X_subset, n_bins=best_bins)
		X_train, X_val, X_test, y_train, y_val, y_test = split_data(cleaned_X, y)
		test_acc = test(best_model, X_test, y_test)
		print(f"\nResults for {name}")
		print(f"Best bins: {best_bins}")
		print(f"Best validation accuracy: {best_acc}")
		print(f"Test accuracy: {test_acc}")
		plt.clf()

		plt.plot(bin_options, accuracies)
		plt.title(f"{name} Visible HMM Bin Size vs. Validation Accuracy")
		plt.xlabel("Bin Size")
		plt.ylabel("Accuracy")
		plt.savefig(f"{name}_visible_hmm.jpg")	

		names.append(name)
		test_accs.append(test_acc)

	plt.clf()
	plt.bar(names, test_accs)
	plt.title(f"Visible HMM Test Accuracy Across EEG Groups")
	plt.xlabel("EEG Group")
	plt.ylabel("Accuracy")
	plt.savefig(f"groups_visible_hmm.jpg")	
		
if __name__ == "__main__":
	X, y = load_arff("EEG Eye State.arff")
	best_model = None
	best_acc = 0
	best_bins = 0

	max_bins = 100
	bin_options = range(2, max_bins, 1)
	accuracies = []
	for n in bin_options:
		cleaned_X = pre_process(X, n_bins=n)
		X_train, X_val, X_test, y_train, y_val, y_test = split_data(cleaned_X, y)
		model = train(X_train, y_train)
		acc = test(model, X_val, y_val)
		if acc > best_acc:
			best_acc = acc
			best_model = model
			best_bins = n
		accuracies.append(acc)
		# print(f"N: {n}, ACC: {acc}")

	cleaned_X = pre_process(X, n_bins=best_bins)
	X_train, X_val, X_test, y_train, y_val, y_test = split_data(cleaned_X, y)
	print(f"Best bins: {best_bins}")
	print(f"Best validation accuracy: {best_acc}")
	test_acc = test(best_model, X_test, y_test)
	print(f"Best test accuracy: {test_acc}")

	plt.plot(bin_options, accuracies)
	plt.title("Visible HMM Bin Size vs. Validation Accuracy")
	plt.xlabel("Bin Size")
	plt.ylabel("Accuracy")
	plt.savefig("visible_hmm.jpg")

	subset_examination(eeg_groups)

	cleaned_cont_X = pre_process(X)
	X_cont_train, _, _, y_train, _, _ = split_data(cleaned_cont_X, y)
	selector = SelectKBest(f_classif, k=3).fit(X_cont_train, y_train)
	original_feature_names = X_cont_train.columns
	selected_indices = selector.get_support(indices=True)
	selected_names = original_feature_names[selected_indices]
	selected_group = {"SelectKBest" : selected_names}
	print("Selected: ", selected_names)

	subset_examination(selected_group)
		