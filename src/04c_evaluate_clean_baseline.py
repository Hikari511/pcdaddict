
from pathlib import Path
import numpy as np
import pandas as pd

from image_features import extract_features

# Lokasi proyek
project_dir = Path(__file__).resolve().parent.parent

dataset_dir = project_dir / "data" / "raw" / "extracted"

split_path = (
    project_dir
    / "data"
    / "processed"
    / "query_gallery_splits_v01.csv"
)

splits = pd.read_csv(split_path)


# Ambil daftar gambar unik dari seluruh putaran
source_paths = sorted(
    splits["relative_path"].unique()
)

print("Jumlah sumber unik:", len(source_paths))

# Simpan fitur di memori
feature_cache = {}

for i, path in enumerate(source_paths, start=1):

    features = extract_features(dataset_dir / path)
    h = features["hog"]
    l = features["lbp"]

    assert len(h) == 8100
    assert len(l) == 10
    assert np.isfinite(h).all()
    assert np.isfinite(l).all()
    assert np.linalg.norm(h) > 0
    assert np.linalg.norm(l) > 0

    feature_cache[path] = features

    if i % 50 == 0:
        print(f"Berhasil memproses {i} gambar")

assert len(feature_cache) == 236

print("\nEKSTRAKSI SELURUH SUMBER BERHASIL")
print("Total gambar:", len(feature_cache))
print("Metode:", ["hog", "lbp"])


from scipy.spatial.distance import cdist

query_results = []
ranking_results = []

for round_id in range(1, 5):

    fold = splits[splits["round"] == round_id]

    query_df = fold[
        fold["role"] == "query"
    ].sort_values("relative_path").reset_index(drop=True)

    gallery_df = fold[
        fold["role"] == "gallery"
    ].sort_values("relative_path").reset_index(drop=True)

    for method in ["hog", "lbp"]:

        # Susun matriks fitur dari cache
        query_matrix = np.stack([
            feature_cache[path][method]
            for path in query_df["relative_path"]
        ])

        gallery_matrix = np.stack([
            feature_cache[path][method]
            for path in gallery_df["relative_path"]
        ])

        # Hitung seluruh jarak query-gallery
        distances = cdist(
            query_matrix,
            gallery_matrix,
            metric="cosine"
        )

        assert distances.shape == (59, 177)
        assert np.isfinite(distances).all()

        gallery_paths = gallery_df[
            "relative_path"
        ].to_numpy()

        gallery_classes = gallery_df[
            "class_id"
        ].to_numpy()

        # Evaluasi satu per satu query
        for i, query in query_df.iterrows():

            # Urutkan berdasarkan jarak terkecil.
            # Jika jarak sama, gunakan path sebagai tie-breaker.
            order = np.lexsort((
                gallery_paths,
                distances[i]
            ))

            sorted_distances = distances[i, order]
            sorted_paths = gallery_paths[order]
            sorted_classes = gallery_classes[order]

            relevant = (
                sorted_classes == query["class_id"]
            )

            assert relevant.sum() == 3

            # Precision at 1
            p1 = int(relevant[0])

            # Average Precision at 5
            rel5 = relevant[:5]
            precision5 = (
                np.cumsum(rel5) / np.arange(1, 6)
            )
            ap5 = float(
                np.sum(precision5 * rel5) / 3
            )

            # Peringkat gambar relevan pertama
            first_relevant_rank = (
                int(np.flatnonzero(relevant)[0]) + 1
            )

            # Margin retrieval:
            # nonrelevan terdekat - relevan terdekat
            margin = float(
                sorted_distances[~relevant].min()
                - sorted_distances[relevant].min()
            )

            query_results.append({
                "round": round_id,
                "method": method,
                "query_path": query["relative_path"],
                "class_id": int(query["class_id"]),
                "top1_path": sorted_paths[0],
                "p_at_1": p1,
                "ap_at_5": ap5,
                "first_relevant_rank": first_relevant_rank,
                "margin": margin
            })

            # Simpan urutan ranking lengkap
            for rank in range(len(order)):
                ranking_results.append({
                    "round": round_id,
                    "method": method,
                    "query_path": query["relative_path"],
                    "gallery_path": sorted_paths[rank],
                    "rank": rank + 1,
                    "distance": float(
                        sorted_distances[rank]
                    ),
                    "relevant": bool(relevant[rank])
                })

        print(
            f"Putaran {round_id} - {method.upper()}: selesai"
        )


# Mengubah hasil menjadi DataFrame
query_result_df = pd.DataFrame(query_results)
ranking_result_df = pd.DataFrame(ranking_results)

# Validasi jumlah hasil
assert len(query_result_df) == 236 * 2
assert len(ranking_result_df) == 236 * 177 * 2

# Ringkasan baseline
summary = query_result_df.groupby("method")[
    ["p_at_1", "ap_at_5"]
].mean()

print("\nHASIL BASELINE SELURUH QUERY")
print(summary.rename(columns={
    "p_at_1": "P@1",
    "ap_at_5": "mAP@5"
}).round(4))

# Simpan hasil penelitian
output_dir = project_dir / "results"
output_dir.mkdir(parents=True, exist_ok=True)

query_result_df.to_csv(
    output_dir / "baseline_clean_query_v01.csv",
    index=False,
    encoding="utf-8-sig"
)

ranking_result_df.to_csv(
    output_dir / "baseline_clean_ranking_v01.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHASIL DISIMPAN")
print("Total evaluasi query:", len(query_result_df))
print("Total baris ranking:", len(ranking_result_df))
print("Folder:", output_dir)


print("\nPILOT GAUSSIAN BLUR — BRENDHI 1")

# Query Brendhi 1 dari putaran pertama
query_row = splits[
    (splits["round"] == 1)
    & (splits["role"] == "query")
    & (splits["class_id"] == 11)
    & (splits["source_id"] == 1)
].iloc[0]

gallery_df = splits[
    (splits["round"] == 1)
    & (splits["role"] == "gallery")
].sort_values("relative_path")

gallery_paths = gallery_df["relative_path"].to_numpy()
gallery_classes = gallery_df["class_id"].to_numpy()

for sigma in [0, 1, 2, 3]:

    query_features = extract_features(
        dataset_dir / query_row["relative_path"],
        sigma=sigma
    )

    for method, q_feature in [
        ("hog", query_features["hog"]),
        ("lbp", query_features["lbp"])
    ]:

        gallery_matrix = np.stack([
            feature_cache[path][method]
            for path in gallery_paths
        ])

        distances = cdist(
            q_feature.reshape(1, -1),
            gallery_matrix,
            metric="cosine"
        )[0]

        order = np.lexsort((
            gallery_paths,
            distances
        ))

        top1_index = order[0]

        is_correct = (
            gallery_classes[top1_index]
            == query_row["class_id"]
        )

        relevant = (
            gallery_classes == query_row["class_id"]
        )

        margin = (
            distances[~relevant].min()
            - distances[relevant].min()
        )

        print(
            f"Sigma={sigma} | "
            f"{method.upper()} | "
            f"Top-1={'BENAR' if is_correct else 'SALAH'} | "
            f"Margin={margin:.6f} | "
            f"Hasil={Path(gallery_paths[top1_index]).name}"
        )
