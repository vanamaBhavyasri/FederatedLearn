
import requests
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

DATASET_URLS = {
    "winequality-red.csv":
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",

    "winequality-white.csv":
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
}


def download_dataset(filename, url):

    file_path = DATA_DIR / filename

    print(f"Downloading {filename}...")

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    file_path.write_bytes(response.content)

    print(f"Saved: {file_path}")


if __name__ == "__main__":

    for filename, url in DATASET_URLS.items():
        download_dataset(filename, url)

    print("\nDataset download completed!")
