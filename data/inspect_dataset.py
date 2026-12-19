
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent


def inspect_file(filename):

    path = DATA_DIR / filename

    print("\n" + "=" * 45)
    print("FILE:", filename)
    print("=" * 45)

    data = pd.read_csv(path)

    print("Shape:", data.shape)
    print("Missing values:", data.isnull().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())

    print("\nTarget distribution:")
    print(data["target"].value_counts().sort_index())

    print("\nFeature range:")
    features = data.drop(columns=["target"])
    print("Minimum:", round(features.min().min(), 4))
    print("Maximum:", round(features.max().max(), 4))


def main():

    files = [
        "winequality_prepared.csv",
        "test_dataset.csv",
        "client_1_data.csv",
        "client_2_data.csv",
        "client_3_data.csv",
        "client_4_data.csv",
        "client_5_data.csv"
    ]

    for filename in files:

        inspect_file(filename)

    print("\nALL DATASET CHECKS COMPLETED")


if __name__ == "__main__":
    main()
