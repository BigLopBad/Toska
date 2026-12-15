import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df["time"] = pd.to_datetime(df["time"])

    return df


def inspect_data(df: pd.DataFrame):
    print("\n--- Shape ---")
    print(df.shape)

    print("\n--- Columns ---")
    print(df.columns.tolist())

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Duplicate Rows ---")
    print(df.duplicated().sum())

    print("\n--- Basic Statistics ---")
    print(df.describe())