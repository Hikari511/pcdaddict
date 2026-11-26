
from pathlib import Path
import numpy as np
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

clean = pd.read_csv(
    results_dir / "baseline_clean_ranking_v01.csv"
)

blur = pd.read_csv(
    results_dir / "blur_ranking_v01.csv"
)

# ======================================
# 1. SANITY CHECK SIGMA 0
# ======================================

keys = [
    "round",
    "method",
    "query_path",
    "gallery_path"
]

sigma0 = blur[
    np.isclose(blur["sigma"], 0.0)
].copy()

comparison = sigma0.merge(
    clean[keys + ["rank", "distance"]].rename(
        columns={
            "rank": "rank_clean",
            "distance": "distance_clean"
        }
    ),
    on=keys,
    how="inner",
    validate="one_to_one"
)

assert len(comparison) == 83544

# Semua posisi ranking harus sama
assert (
    comparison["rank"]
    == comparison["rank_clean"]
).all()

# Semua jarak cosine harus konsisten
assert np.allclose(
    comparison["distance"],
    comparison["distance_clean"],
    rtol=1e-10,
    atol=1e-12
)

print("SANITY CHECK SIGMA 0: LOLOS")
print("Pasangan ranking diperiksa:", len(comparison))


# ======================================
# 2. PEMERIKSAAN TOP-1 LBP
# ======================================

top1_lbp = blur[
    (blur["method"] == "lbp")
    & (blur["rank"] == 1)
].copy()

print("\nPEMERIKSAAN TOP-1 LBP GLOBAL")

for sigma in [0.0, 1.0, 2.0, 3.0]:

    group = top1_lbp[
        np.isclose(top1_lbp["sigma"], sigma)
    ]

    assert len(group) == 236

    unique_top1 = group["gallery_path"].nunique()

    most_common = (
        group["gallery_path"]
        .value_counts()
        .head(3)
    )

    print(f"\nSIGMA = {sigma}")
    print("Jumlah query:", len(group))
    print("Jumlah gambar Top-1 berbeda:", unique_top1)

    print("3 gambar paling sering menjadi Top-1:")

    for path, count in most_common.items():
        print(
            f" - {Path(path).name}: {count} query"
        )
