
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve
)

# STEP 1: Load dataset

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(
    "datasets/healthcare-dataset-stroke-data.csv"
)

df = df.drop("id", axis=1)

X = df.drop("stroke", axis=1)
y = df["stroke"]

# STEP 2: Identify features

numeric_features = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi"
]

categorical_features = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

# STEP 3: Preprocessing

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# STEP 4: Split into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Separate validation data from training data

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)

print("\n========== DATA SPLITTING ==========")
print("Model fitting records:", len(X_fit))
print("Validation records:", len(X_val))
print("Final testing records:", len(X_test))

# STEP 5: Build Logistic Regression pipeline

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

# STEP 6: Initial training

print("\n========== INITIAL MODEL TRAINING ==========")

model.fit(X_fit, y_fit)

# STEP 7: Find the best threshold using validation data

val_probabilities = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)

best_threshold = float(thresholds[best_index])

print("\n========== THRESHOLD TUNING ==========")
print("Default threshold: 0.50")
print("Selected threshold:", round(best_threshold, 4))
print("Validation precision:", round(precision[best_index], 4))
print("Validation recall:", round(recall[best_index], 4))
print("Validation F1 score:", round(f1_scores[best_index], 4))

# STEP 8: Retrain on the complete training dataset

print("\n========== FINAL MODEL TRAINING ==========")

model.fit(X_train, y_train)

# STEP 9: Evaluate on untouched test data

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== FINAL TEST RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Precision:",
    round(precision_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "F1 Score:",
    round(f1_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, test_probabilities), 4)
)

# STEP 10: Confusion matrix

cm = confusion_matrix(y_test, test_predictions)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

os.makedirs("screenshots", exist_ok=True)
os.makedirs("models", exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Stroke", "Stroke"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Logistic Regression - Tuned Threshold")
plt.tight_layout()
plt.savefig("screenshots/tuned_confusion_matrix.png")
plt.show()

# STEP 11: Save tuned model and threshold

joblib.dump(
    model,
    "models/logistic_regression_tuned.pkl"
)

with open("models/threshold.json", "w") as file:
    json.dump(
        {"threshold": best_threshold},
        file,
        indent=4
    )

print("\n========== SAVING COMPLETED ==========")
print("Tuned model saved successfully!")
print("Threshold saved successfully!")
print("Project improvement completed!")
