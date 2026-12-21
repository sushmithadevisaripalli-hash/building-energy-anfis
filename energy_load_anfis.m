% Building Energy Load Prediction with Fuzzy Logic + ANFIS
% Author: Sushmitha Devi Saripalli
%
% Predicts building heating load (kW) from 8 design parameters
% (UCI Energy Efficiency dataset, Tsanas & Xifara 2012, 768 buildings).
% Run with ENB2012_data.xlsx in the same folder. Needs Fuzzy Logic Toolbox
% and Statistics and Machine Learning Toolbox (for the linear baseline).

clear; clc; close all;
rng(42);                                    % reproducible split
if ~isfolder(fullfile(pwd, 'figures')), mkdir(fullfile(pwd, 'figures')); end

%% 1. Load and clean the data
raw  = readmatrix('ENB2012_data.xlsx');
data = raw(:, 1:9);                         % X1..X8 inputs, Y1 = heating load
data = data(~any(isnan(data), 2), :);       % drop blank rows in the sheet
X = data(:, 1:8);
Y = data(:, 9);
featureNames = {'Relative Compactness', 'Surface Area', 'Wall Area', 'Roof Area', ...
                'Overall Height', 'Orientation', 'Glazing Area', 'Glazing Area Distribution'};
fprintf('Buildings: %d\n', size(X, 1));

%% 2. Shuffled 70/30 train/test split
% The sheet is ordered by design, so an unshuffled split would put only
% one glazing-area level in the test set. Shuffle first.
n    = size(X, 1);
perm = randperm(n);
nTr  = round(0.7 * n);
trIdx = perm(1:nTr);
teIdx = perm(nTr+1:end);

% Min-max normalisation fitted on the TRAINING set only (no test leakage)
X_min = min(X(trIdx, :));
X_max = max(X(trIdx, :));
normalize = @(A) (A - X_min) ./ (X_max - X_min);

X_train = normalize(X(trIdx, :));  Y_train = Y(trIdx);
X_test  = normalize(X(teIdx, :));  Y_test  = Y(teIdx);

%% 3. Initial Sugeno FIS
% Grid partitioning with 8 inputs x 3 MFs would create 3^8 = 6,561 rules,
% which is too many to train on 538 samples. Subtractive clustering
% creates one rule per data cluster instead.
genOpt = genfisOptions('SubtractiveClustering', 'ClusterInfluenceRange', 0.9);
inFIS  = genfis(X_train, Y_train, genOpt);
for i = 1:8
    inFIS.Inputs(i).Name = strrep(featureNames{i}, ' ', '_');
end
inFIS.Outputs(1).Name = 'Heating_Load';
fprintf('Fuzzy rules: %d\n', numel(inFIS.Rules));

%% 4. ANFIS training (hybrid: least squares + gradient descent)
EPOCHS  = 50;
anfOpt  = anfisOptions('InitialFIS', inFIS, 'EpochNumber', EPOCHS, ...
                       'DisplayANFISInformation', 0, 'DisplayErrorValues', 0, ...
                       'DisplayStepSize', 0, 'DisplayFinalResults', 0);
[outFIS, trainError] = anfis([X_train, Y_train], anfOpt);

%% 5. Evaluation on the held-out test set
rmse = @(y, yhat) sqrt(mean((y - yhat).^2));
mae  = @(y, yhat) mean(abs(y - yhat));
r2   = @(y, yhat) 1 - sum((y - yhat).^2) / sum((y - mean(y)).^2);

Yhat_init  = evalfis(inFIS,  X_test);
Yhat_anfis = evalfis(outFIS, X_test);

lin = fitlm(X_train, Y_train);              % baseline for comparison
Yhat_lin = predict(lin, X_test);

results = table( ...
    ["Linear regression"; "Initial fuzzy model"; "ANFIS (trained)"], ...
    [rmse(Y_test, Yhat_lin);  rmse(Y_test, Yhat_init);  rmse(Y_test, Yhat_anfis)], ...
    [mae(Y_test, Yhat_lin);   mae(Y_test, Yhat_init);   mae(Y_test, Yhat_anfis)], ...
    [r2(Y_test, Yhat_lin);    r2(Y_test, Yhat_init);    r2(Y_test, Yhat_anfis)], ...
    'VariableNames', {'Model', 'Test_RMSE_kW', 'Test_MAE_kW', 'Test_R2'});
results{:, 2:4} = round(results{:, 2:4}, 3);
disp(results);
fprintf('Final training RMSE: %.3f kW\n', trainError(end));
writetable(results, 'results.csv');

%% 6. Figures (all generated from the trained model above)
% Membership functions for Relative Compactness
f1 = figure('Color', 'w');
plotmf(outFIS, 'input', 1);
title('Membership Functions: Relative Compactness');
xlabel('Relative Compactness (normalized)');
exportgraphics(f1, fullfile('figures', 'mf_plot.png'), 'Resolution', 150);

% Training error curve
f2 = figure('Color', 'w');
plot(1:numel(trainError), trainError, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 4);
title('ANFIS Training Error'); xlabel('Epoch'); ylabel('Training RMSE (kW)'); grid on;
exportgraphics(f2, fullfile('figures', 'training_error.png'), 'Resolution', 150);

% Surface: Wall Area (input 3) and Glazing Area (input 7) vs heating load
f3 = figure('Color', 'w');
gensurf(outFIS, [3 7], 1);
title('Heating Load Surface: Wall Area vs Glazing Area');
xlabel('Wall Area (normalized)'); ylabel('Glazing Area (normalized)'); zlabel('Heating Load (kW)');
exportgraphics(f3, fullfile('figures', 'surface_plot.png'), 'Resolution', 150);

% Predicted vs actual on the test set
f4 = figure('Color', 'w');
scatter(Y_test, Yhat_anfis, 25, 'filled', 'MarkerFaceAlpha', 0.6); hold on;
lims = [min(Y) max(Y)]; plot(lims, lims, 'k--', 'LineWidth', 1);
title(sprintf('ANFIS on Test Set (RMSE = %.2f kW, R^2 = %.3f)', ...
      rmse(Y_test, Yhat_anfis), r2(Y_test, Yhat_anfis)));
xlabel('Actual Heating Load (kW)'); ylabel('Predicted Heating Load (kW)'); grid on; axis equal; xlim(lims); ylim(lims);
exportgraphics(f4, fullfile('figures', 'predicted_vs_actual.png'), 'Resolution', 150);

%% 7. GUI
app = createGUI(outFIS, X_min, X_max, EPOCHS, rmse(Y_test, Yhat_anfis));
drawnow; pause(1);
exportapp(app, fullfile('figures', 'gui.png'));
writeFIS(outFIS, 'energy_load_anfis.fis');
disp('Done: results.csv, energy_load_anfis.fis and figures/ saved.');

%% ---- Local functions -------------------------------------------------
function fig = createGUI(fis, X_min, X_max, epochs, testRMSE)
    fig = uifigure('Name', 'Building Energy Load Prediction Tool (ANFIS)', ...
                   'Position', [100 100 700 470]);
    uilabel(fig, 'Position', [0 420 700 30], 'Text', 'Building Energy Load Prediction', ...
            'FontSize', 20, 'FontWeight', 'bold', 'HorizontalAlignment', 'center', 'FontColor', [0.1 0.2 0.7]);
    uilabel(fig, 'Position', [0 395 700 22], 'Text', 'Fuzzy Logic + ANFIS', ...
            'FontSize', 14, 'HorizontalAlignment', 'center');

    inPanel = uipanel(fig, 'Title', 'Enter Building Parameters', 'Position', [20 20 330 365], 'FontWeight', 'bold');
    labels   = {'Relative Compactness', 'Surface Area (m²)', 'Wall Area (m²)', 'Roof Area (m²)', ...
                'Overall Height (m)', 'Orientation (2–5)', 'Glazing Area (fraction)', 'Glazing Area Distribution'};
    defaults = [0.79 637 343 147 7 3 0.25 3];   % a typical building from the dataset
    fields = cell(1, 8);
    y = 305;
    for i = 1:8
        uilabel(inPanel, 'Position', [10 y 170 22], 'Text', labels{i});
        if i == 8
            fields{i} = uidropdown(inPanel, 'Position', [190 y 120 22], ...
                                   'Items', {'0','1','2','3','4','5'}, 'Value', '3');
        else
            fields{i} = uieditfield(inPanel, 'numeric', 'Position', [190 y 120 22], 'Value', defaults(i));
        end
        y = y - 32;
    end

    outPanel = uipanel(fig, 'Title', 'Prediction Result', 'Position', [370 200 310 185], 'FontWeight', 'bold');
    uilabel(outPanel, 'Position', [0 110 310 22], 'Text', 'Predicted Heating Load', ...
            'HorizontalAlignment', 'center', 'FontSize', 14);
    result = uilabel(outPanel, 'Position', [0 50 310 50], 'Text', '--', 'HorizontalAlignment', 'center', ...
                     'FontSize', 30, 'FontWeight', 'bold', 'FontColor', [0.1 0.55 0.2]);

    infoPanel = uipanel(fig, 'Title', 'Model Information', 'Position', [370 20 310 165], 'FontWeight', 'bold');
    info = {sprintf('Model: ANFIS (Sugeno, %d rules)', numel(fis.Rules)), ...
            sprintf('Training epochs: %d', epochs), ...
            sprintf('Test RMSE: %.2f kW', testRMSE)};
    for k = 1:3
        uilabel(infoPanel, 'Position', [12 110 - 30*k 290 22], 'Text', info{k});
    end

    uibutton(inPanel, 'push', 'Text', 'Predict Load', 'Position', [10 15 140 32], ...
             'BackgroundColor', [0.2 0.6 0.25], 'FontColor', 'w', 'FontWeight', 'bold', ...
             'ButtonPushedFcn', @(~, ~) onPredict());
    uibutton(inPanel, 'push', 'Text', 'Clear', 'Position', [170 15 140 32], ...
             'ButtonPushedFcn', @(~, ~) onClear());

    function onPredict()
        x = zeros(1, 8);
        for j = 1:7, x(j) = fields{j}.Value; end
        x(8) = str2double(fields{8}.Value);
        xn = (x - X_min) ./ (X_max - X_min);
        result.Text = sprintf('%.2f kW', evalfis(fis, xn));
    end
    function onClear()
        for j = 1:7, fields{j}.Value = defaults(j); end
        fields{8}.Value = '3';
        result.Text = '--';
    end
end
