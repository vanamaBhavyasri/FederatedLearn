
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent


def prepare_dataset():

    print("PREPARING RAW DATASET")
    print("---------------------")

    # Load original datasets
    red_data = pd.read_csv(
        DATA_DIR / "winequality-red.csv",
        sep=";"
    )

    white_data = pd.read_csv(
        DATA_DIR / "winequality-white.csv",
        sep=";"
    )

    # Combine red and white records
    data = pd.concat(
        [red_data, white_data],
        ignore_index=True
    )

    # Create binary target
    # Quality >= 6 becomes 1
    # Quality < 6 becomes 0
    data["target"] = (
        data["quality"] >= 6
    ).astype(int)

    # Remove original quality column
    data.drop(
        columns=["quality"],
        inplace=True
    )


    # Remove exact duplicate records
    before = len(data)

    data.drop_duplicates(
     inplace=True
    )

    after = len(data)

    print("Duplicate records removed:", before - after)
    # Shuffle records
    data = data.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # Save unscaled dataset
    output_path = DATA_DIR / "winequality_prepared.csv"

    data.to_csv(
        output_path,
        index=False
    )

    print("\nDATASET PREPARATION COMPLETED")
    print("Total records:", len(data))
    print("Input features:", len(data.columns) - 1)

    print("\nTarget distribution:")
    print(data["target"].value_counts().sort_index())

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    prepare_dataset()
