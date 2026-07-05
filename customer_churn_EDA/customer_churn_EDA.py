import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display the first 5 rows
print(df.head())

# Shape of Dataset
print("\nShape of Dataset:")
print(df.shape)

# Information about Dataset
print("\nDataset Information:")
print(df.info())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check for blank spaces
print("\nBlank spaces in TotalCharges:")
print((df["TotalCharges"] == " ").sum())

# Replace blank spaces with NaN
df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)

# Check missing values again
print("\nMissing Values After Replacing Blank Spaces:")
print(df.isnull().sum())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])

# Check data types
print("\nData Types After Conversion:")
print(df.dtypes)

# Remove rows with missing values
df.dropna(inplace=True)

# Check dataset shape after removing missing values
print("\nShape After Removing Missing Values:")
print(df.shape)

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Create Tenure Groups

bins = [0, 12, 24, 36, 48, 60, 72]

labels = [
    "0-12",
    "13-24",
    "25-36",
    "37-48",
    "49-60",
    "61-72"
]

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# Display first few rows
print(df[["tenure", "TenureGroup"]].head(10))

# Create Average Monthly Spend

df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"]

# Replace infinite values with 0
df["AvgMonthlySpend"] = df["AvgMonthlySpend"].replace([np.inf, -np.inf], 0)

print(df[["TotalCharges", "tenure", "AvgMonthlySpend"]].head())

print(df.head())

# Convert Yes/No columns into 1 and 0

yes_no_columns = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn"
]

for column in yes_no_columns:
    df[column] = df[column].map({"Yes": 1, "No": 0})

print(df[yes_no_columns].head())

# One-Hot Encode categorical columns

df = pd.get_dummies(
    df,
    columns=[
        "Contract",
        "InternetService"
    ]
)

print(df.head())

print(df.info())

df.to_csv(
    "cleaned_data/churn_cleaned.csv",
    index=False
)

print("Cleaned dataset saved successfully!")

plt.figure(figsize=(6,4))

sns.countplot(x="Churn", data=df)

plt.title("Customer Churn Count")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.show()

plt.figure(figsize=(8,5))

sns.countplot(
    x="Contract",
    hue="Churn",
    data=pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
)

plt.title("Contract Type vs Customer Churn")

plt.show()

plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

original_df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

plt.figure(figsize=(8,5))

sns.boxplot(
    x="Churn",
    y="MonthlyCharges",
    data=original_df
)

plt.title("Monthly Charges by Churn")

plt.show()