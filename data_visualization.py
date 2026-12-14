
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv(
    "datasets/healthcare-dataset-stroke-data.csv"
)

os.makedirs("screenshots", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Stroke distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="stroke")
plt.title("Stroke vs Non-Stroke Distribution")
plt.xlabel("Stroke (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("screenshots/stroke_distribution_detail.png")
plt.close()

# 2. Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", hue="stroke",
             bins=30, multiple="stack")
plt.title("Age Distribution by Stroke Class")
plt.xlabel("Age")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("screenshots/age_distribution.png")
plt.close()

# 3. Gender distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="gender", hue="stroke")
plt.title("Gender Distribution by Stroke Class")
plt.xlabel("Gender")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("screenshots/gender_distribution.png")
plt.close()

# 4. Average glucose distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="avg_glucose_level",
             hue="stroke", bins=30, element="step")
plt.title("Glucose Level Distribution by Stroke Class")
plt.xlabel("Average Glucose Level")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("screenshots/glucose_distribution.png")
plt.close()

print("DATA VISUALIZATION COMPLETED!")
print("Four graphs saved successfully in screenshots folder.")
