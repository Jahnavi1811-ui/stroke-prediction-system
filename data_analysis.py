
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load dataset
df = pd.read_csv("datasets/healthcare-dataset-stroke-data.csv")
# Step 2: Display first 5 records
print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# Step 3: Dataset dimensions
print("\n========== DATASET SHAPE ==========")
print("Rows and Columns:", df.shape)

# Step 4: Dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# Step 5: Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Step 6: Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

# Step 7: Stroke distribution
print("\n========== STROKE DISTRIBUTION ==========")
print(df["stroke"].value_counts())

print("\nStroke percentage:")
print(df["stroke"].value_counts(normalize=True) * 100)

# Step 8: Statistical analysis
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# Step 9: Visualize stroke distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="stroke")
plt.title("Stroke vs Non-Stroke Patients")
plt.xlabel("Stroke (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.savefig("screenshots/stroke_distribution.png")
plt.show()

print("\n========== DATASET ANALYSIS COMPLETED ==========")

# Additional Data Analysis

print("\n========== CATEGORICAL VALUES ==========")

categorical_columns = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

for column in categorical_columns:
    print("\n", column)
    print(df[column].value_counts())

# BMI median
print("\n========== BMI ANALYSIS ==========")
print("Median BMI:", df["bmi"].median())

print("\nAdditional analysis completed!")

