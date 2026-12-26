import os
import shutil
import kagglehub

DATA_DIR = "data"
TARGET_FILE = os.path.join(DATA_DIR, "supply_chain.csv")

def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(TARGET_FILE):
        print(f"Dataset already exists at {TARGET_FILE}")
        return TARGET_FILE

    print("Downloading DataCo Smart Supply Chain dataset from Kaggle...")
    path = kagglehub.dataset_download("shashwatwork/dataco-smart-supply-chain-for-big-data-analysis")

    for file_name in os.listdir(path):
        if file_name.lower().endswith(".csv") and "dataco" in file_name.lower():
            src = os.path.join(path, file_name)
            shutil.copy(src, TARGET_FILE)
            print(f"Saved dataset to: {TARGET_FILE}")
            return TARGET_FILE

    raise FileNotFoundError("DataCo CSV file not found in downloaded directory.")

if __name__ == "__main__":
    download_dataset()