
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"

df = pd.read_csv(DATA_PATH)

# Remove identifier / index columns that are not useful for prediction
columns_to_drop = ["CustomerID", "Unnamed: 0"]
df = df.drop(columns=columns_to_drop, errors="ignore")

# Separate features and target
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# 80:20 train-test split with stratification
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save the splits locally
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data preparation completed successfully.")
print("Original dataset shape:", df.shape)
print("Xtrain shape:", Xtrain.shape)
print("Xtest shape:", Xtest.shape)
print("ytrain shape:", ytrain.shape)
print("ytest shape:", ytest.shape)
