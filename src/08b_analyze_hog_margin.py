
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

df = pd.read_csv(
    results_dir / "hog_failure_analysis_v01.csv"
)

# Fokus HOG sigma 3
data = df[
    (df["method"] == "hog")
    & (df["sigma"] == 3.0)
].copy()

assert len(data) == 236
assert data["query_path"].nunique() == 236

data["failed"] = (data["p_at_1"] == 0).astype(int)

assert data["failed"].sum() == 43


# ======================================
# 1. KEGAGALAN MENURUT KUARTIL MARGIN
# ======================================

data["margin_group"] = pd.qcut(
    data["margin_clean"],
    q=4,
    labels=[
        "Q1 - margin terkecil",
        "Q2",
        "Q3",
        "Q4 - margin terbesar"
    ]
)

quartile = data.groupby(
    "margin_group",
    observed=True
).agg(
    total_query=("failed", "size"),
    jumlah_gagal=("failed", "sum"),
    median_margin=("margin_clean", "median")
)

quartile["failure_rate"] = (
    quartile["jumlah_gagal"]
    / quartile["total_query"]
)

print("\nKEGAGALAN MENURUT KUARTIL MARGIN")
print(quartile.round(4).to_string())


# ======================================
# 2. KEGAGALAN PADA LEVEL KELAS
# ======================================

class_summary = data.groupby(
    "class_id"
).agg(
    total_query=("failed", "size"),
    jumlah_gagal=("failed", "sum"),
    median_margin_clean=("margin_clean", "median")
).reset_index()

assert len(class_summary) == 59
assert (class_summary["total_query"] == 4).all()

class_summary["failure_rate"] = (
    class_summary["jumlah_gagal"]
    / class_summary["total_query"]
)

print("\n15 KELAS DENGAN KEGAGALAN TERBANYAK")

print(
    class_summary.sort_values(
        ["jumlah_gagal", "class_id"],
        ascending=[False, True]
    ).head(15).round(4).to_string(index=False)
)


# ======================================
# 3. KORELASI PADA LEVEL KELAS
# ======================================

rho, p_value = spearmanr(
    class_summary["median_margin_clean"],
    class_summary["jumlah_gagal"]
)

print("\nHUBUNGAN MARGIN DAN KEGAGALAN")
print("Spearman rho (level kelas):", round(rho, 4))
print("P-value eksploratif:", round(p_value, 4))


# ======================================
# 4. PERINGKAT RELEVAN PADA QUERY GAGAL
# ======================================

failed = data[data["failed"] == 1]

print("\nPOSISI GAMBAR RELEVAN PERTAMA")
print(
    failed["first_relevant_rank"]
    .value_counts()
    .sort_index()
    .to_string()
)


# ======================================
# 5. SIMPAN HASIL
# ======================================

quartile.to_csv(
    results_dir / "hog_margin_quartiles_v01.csv"
)

class_summary.to_csv(
    results_dir / "hog_class_failure_v01.csv",
    index=False
)

print("\nANALISIS 08B DISIMPAN")
