
import pandas as pd
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("dataset/Churn_Modelling.csv")

print("DATASET INFORMATION")
print("-------------------")
print("Shape:", df.shape)
print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nChurn distribution:")
print(df["Exited"].value_counts())

print("\nChurn percentage:")
print(df["Exited"].value_counts(normalize=True) * 100)

df.describe().to_csv("outputs/statistical_summary.csv")

print("\nData analysis completed!")
