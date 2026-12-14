
import os
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# STEP 1: CREATE REQUIRED FOLDERS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(
    "datasets/healthcare-dataset-stroke-data.csv"
)

df = df.drop("id", axis=1)

X = df.drop("stroke", axis=1)
y = df["stroke"]

print("Dataset loaded successfully!")
print("Features:", X.shape)
print("Target:", y.shape)


# ==========================================
# STEP 3: IDENTIFY FEATURES
# ==========================================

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


# ==========================================
# STEP 4: DATA PREPROCESSING
# ==========================================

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


# ==========================================
# STEP 5: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ==========================================
# STEP 6: DEFINE ML MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# STEP 7: TRAIN AND EVALUATE MODELS
# ==========================================

results = []

for name, classifier in models.items():

    print("\n================================")
    print("TRAINING:", name)
    print("================================")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Generate predictions
    y_pred = pipeline.predict(X_test)
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix:")
    print(cm)

    # Save model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        f"models/{filename}.pkl"
    )

    # Save confusion matrix graph
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Stroke", "Stroke"]
    )

    display.plot(cmap="Blues")

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"screenshots/{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })


# ==========================================
# STEP 8: MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)


# ==========================================
# STEP 9: COMPARISON GRAPH
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

results_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Logistic Regression vs Random Forest")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="best")
plt.tight_layout()

plt.savefig(
    "screenshots/model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# STEP 10: SAVE COMPLETION MESSAGE
# ==========================================

print("\n================================")
print("MODEL TRAINING COMPLETED!")
print("================================")

print("\nSaved files:")
print("- Logistic Regression model")
print("- Random Forest model")
print("- Model comparison CSV")
print("- Individual confusion matrix graphs")
print("- Model comparison graph")

print("\nAll files saved successfully!")
