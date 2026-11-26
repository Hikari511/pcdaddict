
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

clean = pd.read_csv(
    results_dir / "baseline_clean_query_v01.csv"
)

blur = pd.read_csv(
    results_dir / "blur_query_v01.csv"
)

# Ambil HOG saja
clean = clean[clean["method"] == "hog"].copy()

blur = blur[
    (blur["method"] == "hog")
    & (blur["sigma"].isin([1.0, 2.0, 3.0]))
].copy()

# Ambil margin awal setiap query
keys = ["round", "query_path", "class_id"]

clean_reference = clean[
    keys + ["p_at_1", "margin"]
].rename(columns={
    "p_at_1": "p_at_1_clean",
    "margin": "margin_clean"
})

comparison = blur.merge(
    clean_reference,
    on=keys,
    how="left",
    validate="many_to_one"
)

assert len(clean) == 236
assert len(comparison) == 708
assert (comparison["p_at_1_clean"] == 1).all()
assert comparison["margin_clean"].notna().all()


# ====================================
# 1. KEGAGALAN SETIAP SIGMA
# ====================================

print("\nANALISIS KEGAGALAN HOG")

for sigma in [1.0, 2.0, 3.0]:

    group = comparison[
        comparison["sigma"] == sigma
    ]

    failed = group[group["p_at_1"] == 0]
    survived = group[group["p_at_1"] == 1]

    print(f"\nSIGMA = {sigma}")
    print("Total query:", len(group))
    print("Top-1 benar:", len(survived))
    print("Top-1 salah:", len(failed))

    if len(failed) > 0:
        print(
            "Median margin bersih query gagal:",
            round(failed["margin_clean"].median(), 6)
        )

        print(
            "Median margin bersih query bertahan:",
            round(survived["margin_clean"].median(), 6)
        )

        print(
            "Median peringkat relevan pertama",
            "pada query gagal:",
            failed["first_relevant_rank"].median()
        )


# ====================================
# 2. APAKAH KEGAGALAN MENETAP?
# ====================================

def failed_queries(sigma):
    return set(
        comparison.loc[
            (comparison["sigma"] == sigma)
            & (comparison["p_at_1"] == 0),
            "query_path"
        ]
    )


fail2 = failed_queries(2.0)
fail3 = failed_queries(3.0)

print("\nTRANSISI ANTAR SIGMA")

print("Gagal pada sigma 2:", len(fail2))
print("Gagal pada sigma 3:", len(fail3))

print(
    "Gagal pada sigma 2 dan 3:",
    len(fail2 & fail3)
)

print(
    "Gagal sigma 2 lalu pulih sigma 3:",
    len(fail2 - fail3)
)

print(
    "Baru gagal pada sigma 3:",
    len(fail3 - fail2)
)


# ====================================
# 3. IDENTITAS QUERY GAGAL SIGMA 2
# ====================================

failed2 = comparison[
    (comparison["sigma"] == 2.0)
    & (comparison["p_at_1"] == 0)
].sort_values("margin_clean")

print("\nQUERY GAGAL PADA SIGMA 2")

for _, row in failed2.iterrows():
    print(
        f"{Path(row['query_path']).name} | "
        f"margin bersih={row['margin_clean']:.6f} | "
        f"margin blur={row['margin']:.6f} | "
        f"relevan pertama=rank "
        f"{int(row['first_relevant_rank'])} | "
        f"Top-1={Path(row['top1_path']).name}"
    )


# ====================================
# 4. DISTRIBUSI KELAS GAGAL SIGMA 3
# ====================================

failed3 = comparison[
    (comparison["sigma"] == 3.0)
    & (comparison["p_at_1"] == 0)
]

class_counts = (
    failed3.groupby("class_id")
    .size()
    .sort_values(ascending=False)
)

print("\nDISTRIBUSI KELAS GAGAL SIGMA 3")

print("Jumlah kelas terdampak:", len(class_counts))

for class_id, count in class_counts.items():
    print(
        f"Kelas {class_id}: {count} dari 4 query gagal"
    )


# ====================================
# 5. SIMPAN ANALISIS
# ====================================

comparison.to_csv(
    results_dir / "hog_failure_analysis_v01.csv",
    index=False
)

print("\nANALISIS HOG DISIMPAN")
