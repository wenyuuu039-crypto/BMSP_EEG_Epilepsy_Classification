# BMSP_EEG_Epilepsy_Classification
# README: EEG Epilepsy Classification
Project: Binary Classification of Epileptic Seizures from EEG Signals
Environment: MATLAB R2022b
Required Toolboxes: Statistics and Machine Learning Toolbox, Wavelet Toolbox

How to run:
1. Download the dataset Epileptic Seizure Recognition.csv and place it in the same folder as the .m script.
2. Open the main script in MATLAB.
3. Run the script section by section or run the whole script.
4. The code will load data, extract features, split train/test sets, apply oversampling on training data, train random forest, generate all 8 figures and print evaluation metrics to the command window.
5. All figures can be saved as images for insertion into the course report.

Notes:
- Oversampling is only applied on the training set.
- Z-score normalization is only for visualization, not for feature calculation.
- The number of trees can be modified inside the script for parameter testing.
