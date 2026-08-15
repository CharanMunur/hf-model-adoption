import pandas as pd # Import pandas for data manipulation
import numpy as np # Import numpy for numerical operations
from sklearn.linear_model import LogisticRegression # Import Logistic Regression for baseline
from xgboost import XGBClassifier # Import XGBoost for advanced modeling
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix # Import metrics for evaluation
import shap # Import SHAP for model explainability
import matplotlib.pyplot as plt # Import matplotlib to save the SHAP plot

print("1. Loading features dataset...")
df = pd.read_parquet("hub-stats/model_features.parquet") # Load the engineered features

# Convert createdAt to datetime for time-based splitting
df['createdAt'] = pd.to_datetime(df['createdAt'])

print("2. Splitting data by time...")
# Use May 1st as the cutoff date to prevent data leakage (train on past, test on future)
split_date = pd.to_datetime("2025-05-01")

# Split dataset into training (Jan-Apr) and testing (May-Jun)
train_df = df[df['createdAt'] < split_date].copy()
test_df = df[df['createdAt'] >= split_date].copy()

# Drop columns that are not features (ID, Date, and the Target Label)
drop_cols = ['id', 'createdAt', 'target']
X_train = train_df.drop(columns=drop_cols)
y_train = train_df['target']

X_test = test_df.drop(columns=drop_cols)
y_test = test_df['target']

print("\n--- MAJORITY CLASS BASELINE ---")
# Calculate the accuracy of a "dumb" model that always guesses the most common class
majority_class = y_train.mode()[0]
baseline_preds = np.full(shape=y_test.shape, fill_value=majority_class)
baseline_acc = accuracy_score(y_test, baseline_preds)
print(f"Dumb Baseline Accuracy (always predicting class {majority_class}): {baseline_acc:.4f}")

print("\n--- MODEL 1: Logistic Regression (Balanced) ---")
# Train a logistic regression model, balancing class weights to handle the rare 'stable' class
lr_model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
print("LR Balanced Accuracy:", accuracy_score(y_test, lr_preds))
print("LR Confusion Matrix:\n", confusion_matrix(y_test, lr_preds))
print("LR Classification Report:\n", classification_report(y_test, lr_preds, target_names=['declining', 'stable', 'growing']))

print("\n--- MODEL 2: XGBoost (Standard) ---")
# Compute sample weights to force XGBoost to pay attention to the minority classes
from sklearn.utils.class_weight import compute_sample_weight
sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

# Initialize and train the XGBoost classifier
xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'
)
xgb_model.fit(X_train, y_train, sample_weight=sample_weights) # Apply sample weights during training
xgb_preds = xgb_model.predict(X_test)

print("XGBoost Accuracy:", accuracy_score(y_test, xgb_preds))
print("XGBoost Confusion Matrix:\n", confusion_matrix(y_test, xgb_preds))
print("XGBoost Classification Report:\n", classification_report(y_test, xgb_preds, target_names=['declining', 'stable', 'growing']))

print("\n--- MODEL 3: XGBoost (NO DAY-30 DOWNLOADS) ---")
# Drop the heavy-hitter day-30 feature to see if metadata alone can predict trajectory
X_train_no_dl = X_train.drop(columns=['log_downloads_day30'])
X_test_no_dl = X_test.drop(columns=['log_downloads_day30'])

# Initialize and train the metadata-only XGBoost classifier
xgb_model_no_dl = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'
)
xgb_model_no_dl.fit(X_train_no_dl, y_train, sample_weight=sample_weights)
xgb_preds_no_dl = xgb_model_no_dl.predict(X_test_no_dl)
print("XGBoost (Metadata Only) Accuracy:", accuracy_score(y_test, xgb_preds_no_dl))
print("XGBoost (Metadata Only) Classification Report:\n", classification_report(y_test, xgb_preds_no_dl, target_names=['declining', 'stable', 'growing']))

print("\n5. Running SHAP Explainability Analysis (Standard XGBoost)...")
# Initialize SHAP explainer to analyze feature importance of the standard XGBoost model
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# Generate and save the SHAP summary plot as a PNG image
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("Feature Importance in Predicting Model Trajectory (SHAP)")
plt.tight_layout()
plt.savefig("hub-stats/shap_feature_importance.png", dpi=300)
print("Saved SHAP feature importance plot to 'hub-stats/shap_feature_importance.png'")
