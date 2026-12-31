<h1 align="center">EEG Eye-State Classification</h1>

<p align="center"><b>Can simple probabilistic models tell from brain signals whether someone's eyes are open or closed?</b></p>

<p align="center">
  <a href="#results"><img src="docs/badges/research.svg" alt="Research: EEG classification"></a>
  <a href="#run-it"><img src="docs/badges/python.svg" alt="Python 3.13"></a>
  <a href="#how-it-works"><img src="docs/badges/scikit-learn.svg" alt="scikit-learn: Naive Bayes"></a>
  <a href="#how-it-works"><img src="docs/badges/hmmlearn.svg" alt="hmmlearn: hidden Markov models"></a>
  <a href="https://archive.ics.uci.edu/dataset/264/eeg+eye+state"><img src="docs/badges/dataset.svg" alt="Dataset: 14,980 samples"></a>
</p>

<table align="center">
  <tr>
    <td align="center"><a href="https://github.com/pmogrelia"><img src="https://avatars.githubusercontent.com/u/65773563?s=144" width="64" height="64" alt="Paz Mogrelia on GitHub"><br><sub><b>Paz Mogrelia</b></sub></a></td>
    <td align="center"><a href="https://github.com/Chakshan"><img src="https://avatars.githubusercontent.com/u/61529400?s=144" width="64" height="64" alt="Chakshan on GitHub"><br><sub><b>Chakshan</b></sub></a></td>
    <td align="center"><a href="https://github.com/Nakiti"><img src="https://avatars.githubusercontent.com/u/72160854?s=144" width="64" height="64" alt="Nakiti on GitHub"><br><sub><b>Nakiti</b></sub></a></td>
    <td align="center"><a href="https://github.com/dahossou"><img src="https://avatars.githubusercontent.com/u/181898398?s=144" width="64" height="64" alt="Daniel Ahossou on GitHub"><br><sub><b>Daniel Ahossou</b></sub></a></td>
  </tr>
</table>

This project classifies each reading from a 14-channel EEG headset as eyes open or eyes closed. The best model, a hidden Markov model (HMM) trained on labeled eye states, reached **70.2%** test accuracy, averaged over three random splits. Always guessing "open" scores 55.1%.

<p align="center">
  <img src="accuracy_vs_bins.png" width="100%" alt="Validation accuracy against number of bins for three models. Naive Bayes rises from 59% at 2 bins to 68% at 15. The visible HMM falls from 68% at 2 bins to about 45% from 10 bins up. The hidden HMM stays near 55%.">
</p>

The models read EEG voltages as discrete bins, and the right number of bins differs by model. Naive Bayes did best with 15 bins per channel. The visible HMM did best with 2 and fell below the 55.1% baseline from 5 bins up.

## Results

Test accuracy over three random 80/20 splits (seeds 42, 123, and 456), from `evaluate_all_models.py`.

| Model | Input | Mean accuracy | Std. dev. |
| --- | --- | ---: | ---: |
| **Visible HMM** | 2 bins per channel | **70.17%** | 0.50 |
| Categorical Naive Bayes | 15 bins per channel | 67.22% | 0.46 |
| Linear regression, cut at 0.5 | Continuous | 67.07% | 0.32 |
| Hidden HMM, 10 Gaussian states | Continuous | 59.88% | 0.44 |
| Always guess "open" | None | 55.12% | 0.00 |

## How it works

1. **Clean.** Readings outside 1.5 times the interquartile range are replaced with the channel median.
2. **Scale and bin.** Scaling and bin edges are fitted on training data only, then applied to the test data.
3. **Classify.** The visible HMM learns from labeled eye states. The hidden HMM finds its states without labels, then maps each one to the eye state it most often matches.

The hard part was choosing the bins. The visible HMM turns all 14 binned channels into one symbol, so more bins produce more patterns that never appear in training. `tune_bins.py` tries nine widely spaced bin counts for each model, narrows in around the best one, and checks its neighbors. It scores every option on validation data.

The hidden HMM in the chart is a separate two-state version on binned data (`hidden_eye_state_hmm.py`). It scored 55.14% on the test set, no better than guessing.

## Run it

Tested with Python 3.13.

```sh
git clone https://github.com/pmogrelia/eeg-eye-state-classification.git
cd eeg-eye-state-classification
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the [EEG Eye State dataset](https://archive.ics.uci.edu/dataset/264/eeg+eye+state), unzip it, and put `EEG Eye State.arff` in the repository folder. Then run:

```sh
python evaluate_all_models.py
```

It took about four minutes on a 4-core CPU and ends with the mean and standard deviation for each model. To redraw the chart, run `python tune_bins.py`, which also saves the bin counts it finds to `preprocessing.py`.

## Limitations

- **One recording.** All 14,980 samples come from a single 117-second session. The results say nothing about other people or headsets.
- **Shuffled splits.** Samples are shuffled before splitting, so readings taken moments apart land in both training and test data. Expect lower accuracy on an unseen stretch of time.
- **Little use of time.** Shuffling also removes the sequence an HMM is meant to learn. The visible HMM's advantage comes from reading the channels together, not from how eye state changes over time.
- **Outliers.** Outlier limits are computed on the full dataset before splitting.

## Team

- **[Paz Mogrelia](https://github.com/pmogrelia):** data pipeline, Naive Bayes, bin search, linear regression, and multi-seed evaluation.
- **[Chakshan](https://github.com/Chakshan):** data visualization and a second visible HMM built with pomegranate.
- **[Nakiti](https://github.com/Nakiti):** visible HMM and the comparisons of EEG channel groups.
- **[Daniel Ahossou](https://github.com/dahossou):** hidden HMM.

Data: Roesler, O. (2013). [EEG Eye State](https://doi.org/10.24432/C57G7J). UCI Machine Learning Repository, CC BY 4.0.
