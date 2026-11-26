
from pathlib import Path
import numpy as np
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent

results = pd.read_csv(
    project_dir / "results" / "lbp_spatial_query_v01.csv"
)

print("\nAUDIT TOP-1 LBP SPATIAL")

for sigma in [0, 1, 2, 3]:

    group = results[
        np.isclose(results["sigma"], sigma)
    ]

    assert len(group) == 236

    counts = group["top1_path"].value_counts()

    print(f"\nSIGMA = {sigma}")
    print("Jumlah Top-1 unik:", len(counts))
    print("5 gambar paling sering menjadi Top-1:")

    for path, count in counts.head(5).items():
        print(
            f"  {Path(path).name}: {count} query"
        )

    correct = group[group["p_at_1"] == 1]

    print("Jumlah query benar:", len(correct))

    if sigma > 0:
        print("Query yang masih benar:")

        for _, row in correct.iterrows():
            print(
                f"  {Path(row['query_path']).name}"
                f" -> {Path(row['top1_path']).name}"
            )
