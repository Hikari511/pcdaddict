from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from image_features import extract_features
from lbp_spatial_features import extract_lbp_spatial


# ==========================================
# 1. KONFIGURASI
# ==========================================

project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "data" / "raw" / "extracted"
processed_dir = project_dir / "data" / "processed"
results_dir = project_dir / "results"

splits = pd.read_csv(
    processed_dir / "query_gallery_splits_v01.csv"
)

sigmas = [0.0, 1.0, 2.0, 3.0]
source_paths = sorted(splits["relative_path"].unique())

assert len(source_paths) == 236


# ==========================================
# 2. VALIDASI PREPROCESSING
# ==========================================

test_path = next(
    path for path in source_paths
    if Path(path).name == "11 Brendhi 1.jpg"
)

for sigma in sigmas:
    image_path = dataset_dir / test_path

    global_lbp, spatial = extract_lbp_spatial(
        image_path, sigma=sigma
    )

    original_lbp = extract_features(
        image_path, sigma=sigma
    )["lbp"]

    assert np.allclose(
        global_lbp, original_lbp, atol=1e-12
    )
    assert spatial.shape == (160,)
    assert np.isfinite(spatial).all()

print("VALIDASI PREPROCESSING: LOLOS")


# ==========================================
# 3. CACHE FITUR
# ==========================================

print("\nMengekstraksi LBP Spatial...")

feature_cache = {}

for sigma in sigmas:

    feature_cache[sigma] = {
        path: extract_lbp_spatial(
            dataset_dir / path, sigma=sigma
        )[1]
        for path in source_paths
    }

    print(f"Sigma={sigma}: 236 gambar selesai")


# ==========================================
# 4. EVALUASI RETRIEVAL
# ==========================================

query_rows = []
ranking_rows = []

for sigma in sigmas:

    for round_id in range(1, 5):

        fold = splits[splits["round"] == round_id]

        query_df = fold[
            fold["role"] == "query"
        ].sort_values("relative_path").reset_index(drop=True)

        gallery_df = fold[
            fold["role"] == "gallery"
        ].sort_values("relative_path").reset_index(drop=True)

        assert len(query_df) == 59
        assert len(gallery_df) == 177

        query_paths = query_df["relative_path"].to_numpy()
        gallery_paths = gallery_df["relative_path"].to_numpy()
        gallery_classes = gallery_df["class_id"].to_numpy()

        # Query menggunakan sigma yang sedang diuji
        query_matrix = np.stack([
            feature_cache[sigma][path]
            for path in query_paths
        ])

        # Gallery SELALU bersih
        gallery_matrix = np.stack([
            feature_cache[0.0][path]
            for path in gallery_paths
        ])

        distances = cdist(
            query_matrix,
            gallery_matrix,
            metric="cosine"
        )

        assert distances.shape == (59, 177)
        assert np.isfinite(distances).all()

        for i, query in query_df.iterrows():

            order = np.lexsort((
                gallery_paths,
                distances[i]
            ))

            sorted_distances = distances[i, order]
            sorted_relevant = (
                gallery_classes[order] == query["class_id"]
            )

            assert sorted_relevant.sum() == 3

            p1 = int(sorted_relevant[0])

            rel5 = sorted_relevant[:5]
            precision5 = (
                np.cumsum(rel5) / np.arange(1, 6)
            )

            ap5 = float(
                np.sum(precision5 * rel5) / 3
            )

            first_relevant_rank = int(
                np.flatnonzero(sorted_relevant)[0] + 1
            )

            margin = float(
                sorted_distances[~sorted_relevant].min()
                - sorted_distances[sorted_relevant].min()
            )

            query_rows.append({
                "sigma": sigma,
                "round": round_id,
                "method": "lbp_spatial",
                "query_path": query["relative_path"],
                "class_id": int(query["class_id"]),
                "top1_path": gallery_paths[order[0]],
                "p_at_1": p1,
                "ap_at_5": ap5,
                "first_relevant_rank": first_relevant_rank,
                "margin": margin
            })

            for rank, idx in enumerate(order, start=1):
                ranking_rows.append({
                    "sigma": sigma,
                    "round": round_id,
                    "method": "lbp_spatial",
                    "query_path": query["relative_path"],
                    "gallery_path": gallery_paths[idx],
                    "rank": rank,
                    "distance": float(distances[i, idx]),
                    "relevant": bool(
                        gallery_classes[idx]
                        == query["class_id"]
                    )
                })

        print(f"Sigma={sigma} | Putaran={round_id}: selesai")


# ==========================================
# 5. VALIDASI HASIL
# ==========================================

query_results = pd.DataFrame(query_rows)
ranking_results = pd.DataFrame(ranking_rows)

assert len(query_results) == 236 * 4
assert len(ranking_results) == 236 * 177 * 4

assert not query_results.duplicated(
    ["sigma", "round", "query_path"]
).any()


# ==========================================
# 6. TRANSISI DARI BASELINE SPATIAL
# ==========================================

keys = ["round", "query_path"]

clean = query_results[
    query_results["sigma"] == 0
][keys + ["p_at_1"]].rename(
    columns={"p_at_1": "p_at_1_clean"}
)

transitions = query_results.merge(
    clean,
    on=keys,
    how="left",
    validate="many_to_one"
)

assert transitions["p_at_1_clean"].notna().all()

before = transitions["p_at_1_clean"]
after = transitions["p_at_1"]

transitions["transition"] = np.select(
    [
        (before == 1) & (after == 1),
        (before == 1) & (after == 0),
        (before == 0) & (after == 1),
        (before == 0) & (after == 0)
    ],
    [
        "benar_benar",
        "benar_salah",
        "salah_benar",
        "salah_salah"
    ],
    default="ERROR"
)

assert (transitions["transition"] != "ERROR").all()


# ==========================================
# 7. PERGESERAN RANKING RELEVAN
# ==========================================

rank_keys = [
    "round", "query_path", "gallery_path"
]

clean_ranks = ranking_results[
    ranking_results["sigma"] == 0
][rank_keys + ["rank"]].rename(
    columns={"rank": "rank_clean"}
)

relevant_ranks = ranking_results[
    ranking_results["relevant"]
].merge(
    clean_ranks,
    on=rank_keys,
    how="left",
    validate="many_to_one"
)

assert len(relevant_ranks) == 708 * 4
assert relevant_ranks["rank_clean"].notna().all()

relevant_ranks["abs_rank_shift"] = (
    relevant_ranks["rank"]
    - relevant_ranks["rank_clean"]
).abs()

shift_summary = relevant_ranks.groupby(
    "sigma"
)["abs_rank_shift"].agg(
    ["mean", "median", "max"]
).reset_index()


# ==========================================
# 8. RINGKASAN
# ==========================================

summary_rows = []

for sigma, group in transitions.groupby("sigma"):

    counts = group["transition"].value_counts()

    bb = int(counts.get("benar_benar", 0))
    bs = int(counts.get("benar_salah", 0))
    sb = int(counts.get("salah_benar", 0))
    ss = int(counts.get("salah_salah", 0))

    assert bb + bs + sb + ss == 236

    initially_correct = bb + bs

    ftr = (
        bs / initially_correct
        if initially_correct > 0
        else np.nan
    )

    summary_rows.append({
        "method": "lbp_spatial",
        "sigma": sigma,
        "P@1": group["p_at_1"].mean(),
        "mAP@5": group["ap_at_5"].mean(),
        "benar_benar": bb,
        "benar_salah": bs,
        "salah_benar": sb,
        "salah_salah": ss,
        "FTR": ftr,
        "unique_top1": group["top1_path"].nunique()
    })

summary = pd.DataFrame(summary_rows)
summary = summary.merge(
    shift_summary,
    on="sigma",
    validate="one_to_one"
)

summary = summary.rename(columns={
    "mean": "mean_abs_rank_shift",
    "median": "median_abs_rank_shift",
    "max": "max_abs_rank_shift"
})

print("\nHASIL LBP SPATIAL 4x4")
print(summary.round(4).to_string(index=False))


# ==========================================
# 9. SIMPAN HASIL
# ==========================================

results_dir.mkdir(parents=True, exist_ok=True)

query_results.to_csv(
    results_dir / "lbp_spatial_query_v01.csv",
    index=False
)

ranking_results.to_csv(
    results_dir / "lbp_spatial_ranking_v01.csv",
    index=False
)

transitions.to_csv(
    results_dir / "lbp_spatial_transitions_v01.csv",
    index=False
)

summary.to_csv(
    results_dir / "lbp_spatial_summary_v01.csv",
    index=False
)

print("\nHASIL DISIMPAN")
print("Total evaluasi:", len(query_results))
print("Total baris ranking:", len(ranking_results))
