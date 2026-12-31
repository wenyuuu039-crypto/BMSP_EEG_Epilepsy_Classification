# BMSP_EEG_Epilepsy_Classification
This repository contains the MATLAB implementation for epileptic seizure binary classification based on EEG signals.

## Project Overview
This work detects epileptic seizures from EEG recordings using a Random Forest classifier. Five handcrafted features are extracted directly from raw EEG amplitude, following the requirements of the BMSP course project.

- **Task**: Binary classification: Seizure / Non-seizure
- **Tool**: MATLAB R2022b
- **Classifier**: Random Forest (Bagged decision trees)
- **Extracted features**: Mean, Variance, Kurtosis, Spectral Power, Wavelet Energy (db4, 3-level decomposition)

## Dataset
The Epileptic Seizure Recognition Dataset is used.
- Total: 11500 EEG segments, each containing 178 time samples
- Seizure segments: 2300
- Non-seizure segments: 9200
- Original seizure proportion: 0.20
- Data split: 80% training, 20% testing (stratified sampling)
- Imbalance handling: Oversample seizure samples only in the training set to balance classes.

## Prerequisites
- MATLAB
- Wavelet Toolbox
- Dataset file: `Epileptic Seizure Recognition.csv`
- Place the CSV file in the same folder as the MATLAB script before execution.

## Instructions
1. Download or clone this repository.
2. Put `epileptic_seizure_classify.m` and `Epileptic Seizure Recognition.csv` in the same directory.
3. Open the script in MATLAB.
4. Run the script.
5. Quantitative results are printed in the Command Window. Eight figures will be generated automatically.

## Experimental Results
```Loaded: 11500 segments, 178 samples per segment
Seizure samples: 2300    Non-seizure samples: 9200
Seizure ratio: 0.2000

Train size: 9200, Test size: 2300
Balanced train: Non=7360, Seizure=7360

==== Test-set Performance (Raw features, Balanced Train RF) ====
Accuracy:    0.9670
Precision:   0.8810
Recall:      0.9652
Specificity: 0.9674
F1-score:    0.9212
AUC:         0.9909
Confusion Matrix (rows=true, cols=pred):
1780          60
16         444
```

## Output Figures
1. Class distribution of the full dataset
2. Raw EEG waveforms: seizure and non-seizure examples
3. Z-score normalized EEG for visualization only
4. Boxplots showing the distribution of the five extracted features
5. Confusion matrix chart
6. ROC curve with AUC value
7. Feature importance of the Random Forest model
8. Performance curve with different numbers of decision trees

## Notes
- Z-score normalization is applied only for visualization and is not used for feature extraction.
- `rng(0)` is fixed to guarantee reproducibility.
- The final model uses 100 decision trees.
- The dataset can be removed from the repository if the file size is too large; add the dataset download link in this file in that case.
