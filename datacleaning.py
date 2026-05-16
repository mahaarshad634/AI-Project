import pandas as pd
import numpy as np

# =========================
# Load Dataset
# =========================

df = pd.read_csv("diabetes.csv")

# =========================
# Display First 5 Rows
# =========================

print("First 5 Rows:")
print(df.head())

# =========================
# Dataset Information
# =========================

print("\nDataset Info:")
print(df.info())

# =========================
# Check Missing Values
# =========================

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# =========================
# Remove Duplicate Rows
# =========================

df = df.drop_duplicates()

# =========================
# Standardize Column Names
# =========================

df.columns = [
    col.strip().replace(" ", "_").lower()
    for col in df.columns
]

# =========================
# Columns Where 0 is Invalid
# =========================

cols_with_zero = [
    'glucose',
    'bloodpressure',
    'skinthickness',
    'insulin',
    'bmi'
]

# =========================
# Replace 0 with NaN
# =========================

for col in cols_with_zero:
    df[col] = df[col].replace(0, np.nan)

# =========================
# Fill Missing Values with Mean
# =========================

for col in cols_with_zero:

    mean_value = df[col].mean()

    df[col] = df[col].fillna(mean_value)

# =========================
# Check Missing Values Again
# =========================

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# =========================
# Display Cleaned Dataset
# =========================

print("\nCleaned Dataset:")
print(df.head())

# =========================
# Save Cleaned Dataset
# =========================

df.to_csv("cleaned_diabetes.csv", index=False)

print("\nDataset cleaned successfully!")