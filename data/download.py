"""Download script (spec 6.1: data/ holds a download script, no raw data in git).

Downloads Chest X-Ray Images (Pneumonia) with kagglehub (about 1.2 GB, cached by kagglehub) and prints
the folder that contains train/, val/ and test/. Run from the repository root:

    python data/download.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import DATASET, download, find_data_root  # noqa: E402

if __name__ == "__main__":
    root = find_data_root(download(DATASET))
    counts = {s: sum(len(os.listdir(os.path.join(root, s, c))) for c in ("NORMAL", "PNEUMONIA")
                     if os.path.isdir(os.path.join(root, s, c))) for s in ("train", "val", "test")}
    print("dataset folder:", root)
    print("files per Kaggle folder (not our split):", counts)
