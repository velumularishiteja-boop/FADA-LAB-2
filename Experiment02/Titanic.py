import time
import numpy as np
import pandas as pd

# 1. Load
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# 2. Inspect
print(df.shape)
print(df.dtypes)
print(df.isna().sum())

print("Duplicates:", df.duplicated().sum())

# 3. Clean
df = df.drop_duplicates()

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

df = df.drop(columns="Cabin")

df["Pclass"] = df["Pclass"].astype("category")
df["Sex"] = df["Sex"].astype("category")

# 4. Filter, sort, group
women_first = df[
    (df["Sex"] == "female") & (df["Pclass"] == 1)
]

print("First-class women:", len(women_first))

print(
    df.sort_values("Fare", ascending=False)
    [["Name", "Fare"]].head()
)

print(
    df.groupby(["Pclass", "Sex"], observed=True)
    ["Survived"].mean().round(2)
)

print(
    df.groupby("Pclass", observed=True)
    ["Fare"].agg(["mean", "max"]).round(2)
)

# 5. NumPy vs loop
# Add 10% tax to 1,000,000 fares

fares = np.tile(
    df["Fare"].to_numpy(), 1200
)[:1_000_000]

start = time.perf_counter()

loop_result = [f * 1.1 for f in fares.tolist()]

loop_time = time.perf_counter() - start

start = time.perf_counter()

numpy_result = fares * 1.1

numpy_time = time.perf_counter() - start

print(
    f"Loop: {loop_time:.4f}s | "
    f"NumPy: {numpy_time:.4f}s | "
    f"{loop_time / numpy_time:.0f}x faster"
)
