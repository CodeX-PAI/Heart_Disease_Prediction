import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def load_train_data(csv_path="heart.csv", test_size=0.2, random_state=42, verbose=False):
    # 1. Load the data. "?" means a missing value.
    df = pd.read_csv(csv_path, names=COLUMNS, na_values="?")
    total_rows = len(df)

    # 2. Find the rows that have missing values
    rows_with_missing = int(df.isnull().any(axis=1).sum())

    # 3. Drop those rows
    df = df.dropna().copy()

    # 4. Target: 0 = no disease, 1-4 = disease -> turn all values above 0 into 1
    df["target"] = (df["target"] > 0).astype(int)

    # 5. Split into features (X) and target (y)
    X = df.drop(columns=["target"])
    y = df["target"]

    # 6. 80/20 split. random_state=42 makes it the same every time.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if verbose:
        print("Total rows:", total_rows)
        print("Rows with missing values:", rows_with_missing)
        print("Rows after dropping:", len(df))
        print("Target counts (0 = no disease, 1 = disease):")
        print(y.value_counts())
        print("X_train:", X_train.shape, "| X_test:", X_test.shape)
        print("y_train:", y_train.shape, "| y_test:", y_test.shape)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    load_train_data(verbose=True)