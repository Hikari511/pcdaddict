
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent

result_path = (
    project_dir
    / "results"
    / "baseline_clean_query_v01.csv"
)

results = pd.read_csv(result_path)

# Memilih hasil HOG
hog_results = results[
    results["method"] == "hog"
]

print("Jumlah query HOG:", len(hog_results))

print("\nSTATISTIK MARGIN HOG")
print(hog_results["margin"].describe())

print("\n5 QUERY HOG DENGAN MARGIN TERKECIL")
print(
    hog_results.nsmallest(
        5, "margin"
    )[["query_path", "margin"]].to_string(index=False)
)
