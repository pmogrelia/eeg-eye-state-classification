import pandas as pd
import numpy as np
from hmmlearn import hmm
from scipy.io import arff
from utils import replace_outliers_with_median, bucketize


data, meta = arff.loadarff('EEG_Eye_State.arff')
df = pd.DataFrame(data)


eeg_cols = [
    'AF3', 
    'F7',
    'F3',
    'F4',
    'F8',
    'FC5',
    'FC6',
    'T7',
    'T8',
    'P7',
    'P8',
    'O1',
    'O2',
    'eyeDetection'
]

eeg_data = df[eeg_cols[:-1]].astype(float)

eeg_clean = replace_outliers_with_median(eeg_data)
eeg_discrete = bucketize(eeg_clean, n=10)

eeg_nparray = eeg_discrete.values.astype(int)

## hmmlearn docs
model = hmm.CategoricalHMM(
    n_components=4, n_iter=100, random_state=72
)

## we could change this once we increase and scale the model but for milestone 2, we want to see how well a model does given most data
split = int(0.9 * len(eeg_nparray))
train_data = eeg_nparray[:split]
test_data = eeg_nparray[split:]

model.fit(train_data)


context = test_data[:90]
real_next = test_data[90:100]

_, states = model.decode(context)
last_state = states[-1]

predictions = []
current_state = last_state

for i in range(10):
    next_state = np.random.choice(4, p=model.transmat_[current_state])

    observations = []
    for j in range(14): 
        probability = model.emissionprob_[next_state][j]
        value = np.random.choice(10, p=probability)
        observations.append(value)

    predictions.append(observations)
    current_state = next_state

predictions = np.array(predictions)

## can right a proper function for this later

matched_prediction = np.sum(predictions == real_next)
totalpred = real_next.size

## function for this too

match_accuracy = matched_prediction / totalpred
mae = np.mean(np.abs(real_next - predictions))

print(f"\nResults:")
print(f"Accuracy Percentage: {match_accuracy: .4f}")
print(f"Mean Absolute Error: {mae: .4f} bins")





