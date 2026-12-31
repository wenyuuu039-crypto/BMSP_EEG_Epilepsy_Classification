% BMSP Course Project: Epileptic Seizure Binary Classification
% MATLAB R2022b, adapted to CSV: Unnamed,X1..X178,y
% Fixed: features extracted from RAW amplitude (not z-scored per segment)
clear; clc; close all;
rng(0);

%% ========== 1. Load Data ==========
T = readtable('Epileptic Seizure Recognition.csv', ...
    'VariableNamingRule','preserve');

featureVars = arrayfun(@(k) sprintf('X%d',k), 1:178, 'UniformOutput', false);
X_all = T{:, featureVars};          % 11500 x 178 double
Y_all = T{:, 'y'};                  % 11500 x 1 double (1..5)

if iscell(Y_all) || isstring(Y_all)
    Y_all = str2double(string(Y_all));
end
Y_all = Y_all(:);

fprintf('Loaded: %d segments, %d samples per segment\n', ...
    size(X_all,1), size(X_all,2));
cnt_seizure = sum(Y_all == 1);
cnt_non     = sum(Y_all ~= 1);
fprintf('Seizure samples: %d    Non-seizure samples: %d\n', ...
    cnt_seizure, cnt_non);
fprintf('Seizure ratio: %.4f\n', cnt_seizure / numel(Y_all));

% Binary label: 1 = Seizure, 2~5 = Non-seizure
Y_bin_num = double(Y_all == 1);
Y_bin = categorical(Y_bin_num, [0 1], {'Non-seizure','Seizure'});

%% ========== 2. Visualization-only z-score (NOT used for features) ==========
X_norm_vis = zeros(size(X_all));
for i = 1:size(X_all,1)
    sig = X_all(i,:);
    X_norm_vis(i,:) = (sig - mean(sig)) / (std(sig) + eps);
end

%% ========== 3. Feature Extraction from RAW amplitude ==========
% Course requirement: mean, variance, kurtosis, spectral power, wavelet energy
N = size(X_all,1);
feat = zeros(N, 5);
for i = 1:N
    s = X_all(i,:);                       % Use raw amplitude, no z-score
    mu     = mean(s);
    vari   = var(s);
    kurt   = kurtosis(s);
    fft_s  = abs(fft(s));
    spec_power = mean(fft_s.^2);
    [c, ~] = wavedec(s, 3, 'db4');        % Requires Wavelet Toolbox
    wave_energy = sum(c.^2);

    feat(i,:) = [mu, vari, kurt, spec_power, wave_energy];
end
featNames = {'Mean','Variance','Kurtosis','SpectralPower','WaveletEnergy'};

%% ========== 4. Train / Test Split 80%-20% (stratified) ==========
cv = cvpartition(Y_bin, 'HoldOut', 0.2);
X_train = feat(training(cv), :);
Y_train = Y_bin(training(cv));
X_test  = feat(test(cv), :);
Y_test  = Y_bin(test(cv));

fprintf('\nTrain size: %d, Test size: %d\n', ...
    size(X_train,1), size(X_test,1));

%% ========== 5. Handle Class Imbalance: oversample minority in TRAIN only ==========
idxTrainSeiz = find(Y_train == 'Seizure');
idxTrainNon  = find(Y_train == 'Non-seizure');

nSeiz = numel(idxTrainSeiz);
nNon  = numel(idxTrainNon);
targetSeiz = nNon;

if nSeiz < targetSeiz
    idxOversample = idxTrainSeiz(randi(nSeiz, targetSeiz - nSeiz, 1));
    idxTrainSeizBal = [idxTrainSeiz; idxOversample];
else
    idxTrainSeizBal = idxTrainSeiz;
end

idxTrainBal = [idxTrainNon; idxTrainSeizBal];
X_train_bal = X_train(idxTrainBal, :);
Y_train_bal = Y_train(idxTrainBal);

fprintf('Balanced train: Non=%d, Seizure=%d\n', ...
    sum(Y_train_bal=='Non-seizure'), sum(Y_train_bal=='Seizure'));

%% ========== 6. Random Forest ==========
ntree = 100;
t = templateTree('NumPredictorsToSample','all', 'MinLeafSize', 5);
model = fitcensemble(X_train_bal, Y_train_bal, ...
    'Method','Bag', 'Learners', t, 'NumLearningCycles', ntree);

%% ========== 7. Prediction & Metrics ==========
Y_pred = predict(model, X_test);

cm = confusionmat(Y_test, Y_pred);
tp = cm(2,2); fp = cm(1,2);
fn = cm(2,1); tn = cm(1,1);

acc    = (tp + tn) / sum(cm(:));
prec   = tp / (tp + fp + eps);
recall = tp / (tp + fn + eps);
f1     = 2 * prec * recall / (prec + recall + eps);
spec   = tn / (tn + fp + eps);

[~, scores] = predict(model, X_test);   % Column 2 = probability of Seizure
score_seiz = scores(:, 2);
[Xroc, Yroc, ~, AUC] = perfcurve(Y_test, score_seiz, 'Seizure');

fprintf('\n==== Test-set Performance (Raw features, Balanced Train RF) ====\n');
fprintf('Accuracy:    %.4f\n', acc);
fprintf('Precision:   %.4f\n', prec);
fprintf('Recall:      %.4f\n', recall);
fprintf('Specificity: %.4f\n', spec);
fprintf('F1-score:    %.4f\n', f1);
fprintf('AUC:         %.4f\n', AUC);
disp('Confusion Matrix (rows=true, cols=pred):');
disp(cm);

%% ========== Figure 1: Class Distribution ==========
figure('Color','w','Name','Class Distribution');
bar([cnt_non, cnt_seizure]);
set(gca,'XTickLabel',{'Non-seizure','Seizure'});
ylabel('Number of segments');
title('Class Distribution (Full Dataset)');
grid on;
text(1, cnt_non, sprintf('%d',cnt_non), ...
    'HorizontalAlignment','center','VerticalAlignment','bottom');
text(2, cnt_seizure, sprintf('%d',cnt_seizure), ...
    'HorizontalAlignment','center','VerticalAlignment','bottom');

%% ========== Figure 2: Raw EEG Examples ==========
figure('Color','w','Name','Raw EEG Examples');
subplot(2,1,1);
idxS = find(Y_all == 1, 1);
plot(X_all(idxS,:), 'LineWidth', 1.2);
title(sprintf('Raw EEG - Seizure (segment #%d)', idxS));
xlabel('Sample'); ylabel('Amplitude'); grid on;

subplot(2,1,2);
idxN = find(Y_all ~= 1, 1);
plot(X_all(idxN,:), 'LineWidth', 1.2);
title(sprintf('Raw EEG - Non-seizure (segment #%d)', idxN));
xlabel('Sample'); ylabel('Amplitude'); grid on;

%% ========== Figure 3: Normalized EEG Examples (visualization only) ==========
figure('Color','w','Name','Normalized EEG Examples');
subplot(2,1,1);
plot(X_norm_vis(idxS,:), 'LineWidth', 1.2);
title('Z-score Normalized - Seizure');
xlabel('Sample'); ylabel('Normalized Amplitude'); grid on;

subplot(2,1,2);
plot(X_norm_vis(idxN,:), 'LineWidth', 1.2);
title('Z-score Normalized - Non-seizure');
xlabel('Sample'); ylabel('Normalized Amplitude'); grid on;

%% ========== Figure 4: Feature Boxplots by Class (raw features) ==========
figure('Color','w','Name','Feature Distributions');
for k = 1:size(feat,2)
    subplot(2,3,k);
    boxplot(feat(:,k), Y_bin);
    title(featNames{k});
    grid on;
end
sgtitle('Feature Distributions by Class (Raw Amplitude)');

%% ========== Figure 5: Confusion Chart (with percentages) ==========
figure('Color','w','Name','Confusion Matrix');
confusionchart(Y_test, Y_pred, ...
    'Title','Confusion Matrix (Seizure vs Non-seizure)', ...
    'RowSummary','row-normalized', ...
    'ColumnSummary','column-normalized');

%% ========== Figure 6: ROC Curve ==========
figure('Color','w','Name','ROC Curve');
plot(Xroc, Yroc, 'LineWidth', 2);
hold on;
plot([0 1],[0 1],'k--','LineWidth',1);
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(sprintf('ROC Curve (AUC = %.4f)', AUC));
legend('Random Forest','Chance','Location','southeast');
grid on;

%% ========== Figure 7: Feature Importance ==========
imp = predictorImportance(model);
figure('Color','w','Name','Feature Importance');
bar(imp);
xticks(1:numel(featNames));
xticklabels(featNames);
xtickangle(30);
title('Feature Importance (Random Forest)');
ylabel('Importance Score');
grid on;

%% ========== Figure 8: Number of Trees vs Performance ==========
treeList = [10 25 50 100 150];
accList = zeros(size(treeList));
f1List  = zeros(size(treeList));
for ti = 1:numel(treeList)
    mdl = fitcensemble(X_train_bal, Y_train_bal, ...
        'Method','Bag','Learners',t, ...
        'NumLearningCycles', treeList(ti));
    yp = predict(mdl, X_test);
    cmt = confusionmat(Y_test, yp);
    tp2 = cmt(2,2); fp2 = cmt(1,2); fn2 = cmt(2,1); tn2 = cmt(1,1);
    accList(ti) = (tp2+tn2)/sum(cmt(:));
    pr2 = tp2/(tp2+fp2+eps);
    rc2 = tp2/(tp2+fn2+eps);
    f1List(ti) = 2*pr2*rc2/(pr2+rc2+eps);
end

figure('Color','w','Name','Trees vs Performance');
yyaxis left;
plot(treeList, accList, '-o','LineWidth',1.5);
ylabel('Accuracy');
yyaxis right;
plot(treeList, f1List, '-s','LineWidth',1.5);
ylabel('F1-score');
xlabel('Number of Trees');
title('Performance vs Number of Trees');
legend('Accuracy','F1','Location','southeast');
grid on;

fprintf('\nAll figures generated successfully.\n');
