
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

print("\n========== MODEL EXPLAINABILITY ==========")

# Load the trained Logistic Regression model
model = joblib.load(
    "models/logistic_regression_tuned.pkl"
)

# Extract preprocessing and classifier
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Extract Logistic Regression coefficients
coefficients = classifier.coef_[0]

# Create feature importance dataframe
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# Sort by absolute coefficient magnitude
importance_df["Absolute Influence"] = (
    importance_df["Coefficient"].abs()
)

importance_df = importance_df.sort_values(
    by="Absolute Influence",
    ascending=False
)

print("\nTop 15 influential model features:")
print(
    importance_df[
        ["Feature", "Coefficient"]
    ].head(15).to_string(index=False)
)

# Save results
os.makedirs("screenshots", exist_ok=True)

importance_df.to_csv(
    "models/feature_explainability.csv",
    index=False
)

# Visualize top 15 features
top_features = importance_df.head(15).sort_values(
    "Coefficient"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.axvline(0, color="black", linewidth=0.8)

plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Features")
plt.title("Model Explainability - Top 15 Features")

plt.tight_layout()

plt.savefig(
    "screenshots/feature_explainability.png",
    dpi=300
)

plt.show()

print("\nExplainability analysis completed!")
print("Results saved in models folder.")
print("Graph saved in screenshots folder.")
