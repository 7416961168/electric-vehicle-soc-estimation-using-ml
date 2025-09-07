% Load datasetev_battery_data.csv
data = readtable('evb.xlsx');
% Define features (X) and target (y)
X = data{:, {'Voltage', 'Current', 'Temperature', 'ActualSOC'}}; % Adjust column names as necessary
y = data.PredictedSOC;

% Split data into training and testing sets
cv = cvpartition(size(data, 1), 'HoldOut', 0.2); % 80% train, 20% test
idx = cv.test;

% Separate to training and test data
X_train = X(~idx, :);
y_train = y(~idx, :);
X_test = X(idx, :);
y_test = y(idx, :);

% Create Random Forest model
rf = TreeBagger(100, X_train, y_train, 'Method', 'regression', 'OOBPrediction', 'On', 'MinLeafSize', 1);

% Make predictions
y_pred = predict(rf, X_test);

% Evaluate model
rmse = sqrt(mean((y_test - y_pred).^2));
fprintf('RMSE: %.2f%%\n', rmse);

% Plot predicted vs actual SOC
figure;
scatter(y_test, y_pred);
xlabel('Actual SOC (%)');
ylabel('Predicted SOC (%)');
title('SOC Estimation using Random Forest');
grid on;

% Plot SOC estimation over time
figure;
hold on;
plot(y_test, 'b', 'DisplayName', 'Actual SOC');
plot(y_pred, 'r--', 'DisplayName', 'Predicted SOC');
xlabel('Sample Index');
ylabel('SOC (%)');
title('SOC Estimation over Time');
legend show;
grid on;