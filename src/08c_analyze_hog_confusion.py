
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent

results_dir = project_dir / "results"
processed_dir = project_dir / "data" / "processed"

# Hasil analisis HOG sebelumnya
df = pd.read_csv(
    results_dir / "hog_failure_analysis_v01.csv"
)

# Manifest untuk mendapatkan nama dan kelas motif
manifest = pd.read_csv(
    processed_dir / "manifest_sources_v01.csv"
)

# Fokus pada kegagalan sigma 3
failed = df[
    (df["method"] == "hog")
    & (df["sigma"] == 3.0)
    & (df["p_at_1"] == 0)
].copy()

assert len(failed) == 43

# Peta informasi motif berdasarkan path gambar
info = manifest.drop_duplicates(
    "relative_path"
).set_index("relative_path")

# Kelas query dan kelas hasil retrieval
failed["query_motif"] = failed[
    "query_path"
].map(info["motif_name"])

failed["top1_class_id"] = failed[
    "top1_path"
].map(info["class_id"])

failed["top1_motif"] = failed[
    "top1_path"
].map(info["motif_name"])

assert failed[
    ["query_motif", "top1_class_id", "top1_motif"]
].notna().all().all()

assert (
    failed["class_id"] != failed["top1_class_id"]
).all()

# =====================================
# 1. PASANGAN KELAS YANG TERTUKAR
# =====================================

confusion = failed.groupby(
    [
        "class_id",
        "query_motif",
        "top1_class_id",
        "top1_motif"
    ]
).agg(
    jumlah_kegagalan=("query_path", "size")
).reset_index()

confusion = confusion.sort_values(
    "jumlah_kegagalan",
    ascending=False
)

print("\nPASANGAN MOTIF YANG TERTUKAR")
print(confusion.head(20).to_string(index=False))

# =====================================
# 2. GAMBAR SALAH YANG SERING TOP-1
# =====================================

print("\nGAMBAR YANG SERING MENJADI TOP-1 SALAH")

top_wrong = (
    failed["top1_path"]
    .value_counts()
    .head(10)
)

for path, count in top_wrong.items():
    print(f"{Path(path).name}: {count} query")

# =====================================
# 3. SIMPAN HASIL
# =====================================

confusion.to_csv(
    results_dir / "hog_confusion_pairs_v01.csv",
    index=False
)

failed.to_csv(
    results_dir / "hog_failed_queries_sigma3_v01.csv",
    index=False
)

print("\nANALISIS 08C DISIMPAN")
print("Total query gagal:", len(failed))
print("Pasangan kelas tertukar:", len(confusion))
