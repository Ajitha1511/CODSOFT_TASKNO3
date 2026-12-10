
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("dataset/Churn_Modelling.csv")

# Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Exited")
plt.title("Customer Churn Distribution")
plt.xlabel("Exited (0 = Stayed, 1 = Left)")
plt.ylabel("Number of Customers")
plt.savefig("outputs/churn_distribution.png")
plt.show()

# Churn by geography
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="Geography", hue="Exited")
plt.title("Customer Churn by Geography")
plt.savefig("outputs/churn_by_geography.png")
plt.show()

# Churn by gender
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender", hue="Exited")
plt.title("Customer Churn by Gender")
plt.savefig("outputs/churn_by_gender.png")
plt.show()

# Age distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="Age", hue="Exited", kde=True)
plt.title("Customer Age and Churn")
plt.savefig("outputs/age_distribution.png")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

print("Data visualization completed!")
