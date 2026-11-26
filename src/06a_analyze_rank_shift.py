
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

clean = pd.read_csv(
    results_dir / "baseline_clean_ranking_v01.csv"
)

blur = pd.read_csv(
    results_dir / "blur_ranking_v01.csv"
)

# Identitas satu pasangan query dan gallery
keys = [
    "round",
    "method",
    "query_path",
    "gallery_path"
]

# Gabungkan peringkat kondisi bersih dan blur
comparison = blur.merge(
    clean[keys + ["rank"]].rename(
        columns={"rank": "rank_clean"}
    ),
    on=keys,
    how="left",
    validate="many_to_one"
)

assert len(comparison) == len(blur)
assert comparison["rank_clean"].notna().all()

# Menghitung perubahan posisi
comparison["rank_shift"] = (
    comparison["rank"]
    - comparison["rank_clean"]
)

# Fokus pertama: gambar dari kelas yang relevan
relevant = comparison[
    comparison["relevant"]
].copy()

relevant["abs_rank_shift"] = (
    relevant["rank_shift"].abs()
)

summary = relevant.groupby(
    ["method", "sigma"]
)["abs_rank_shift"].agg(
    ["count", "mean", "median", "max"]
)

print("\nPERGESERAN PERINGKAT GAMBAR RELEVAN")
print(summary.round(3))
