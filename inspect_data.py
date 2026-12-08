import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('data/student_dropout_risk_2026.csv')

print("=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)
print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\n" + "=" * 80)
print("COLUMN NAMES AND DATA TYPES")
print("=" * 80)
print(df.dtypes)

print("\n" + "=" * 80)
print("FIRST FEW ROWS")
print("=" * 80)
print(df.head(10))

print("\n" + "=" * 80)
print("BASIC STATISTICS")
print("=" * 80)
print(df.describe())

print("\n" + "=" * 80)
print("TARGET VARIABLE: dropout")
print("=" * 80)
print(df['dropout'].value_counts())
print(f"\nClass distribution (%):")
print(df['dropout'].value_counts(normalize=True) * 100)

print("\n" + "=" * 80)
print("MISSING VALUES")
print("=" * 80)
missing = df.isnull().sum()
if missing.sum() == 0:
    print("No missing values found!")
else:
    print(missing[missing > 0])

print("\n" + "=" * 80)
print("DUPLICATE ROWS")
print("=" * 80)
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")

print("\n" + "=" * 80)
print("CATEGORICAL COLUMNS")
print("=" * 80)
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    print(f"\n{col}: {df[col].nunique()} unique values")
    print(df[col].value_counts())

print("\n" + "=" * 80)
print("KEY OBSERVATIONS FOR DATA LEAKAGE ANALYSIS")
print("=" * 80)
print("\nColumns that might indicate data leakage:")
print("- gpa_semester_1, gpa_semester_2: Available after semesters complete")
print("- units_passed, units_failed: Known only after semester ends")
print("- attendance_rate, assignments_submitted_rate: Cumulative metrics")
print("- missed_deadlines: Accumulates over time")
print("- semester: Current semester (1-8)")
print("\nThese features would NOT be available at admission time.")
print("They represent performance DURING the student's academic journey.")
