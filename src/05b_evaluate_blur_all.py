
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from image_features import extract_features


# ============================================
# 1. KONFIGURASI PROYEK
# ============================================

project_dir = Path(__file__).resolve().parent.parent

dataset_dir = project_dir / "data" / "raw" / "extracted"
processed_dir = project_dir / "data" / "processed"
results_dir = project_dir / "results"

results_dir.mkdir(parents=True, exist_ok=True)

splits = pd.read_csv(
    processed_dir / "query_gallery_splits_v01.csv"
)

baseline = pd.read_csv(
    results_dir / "baseline_clean_query_v01.csv"
)

sigmas = [0.0, 1.0, 2.0, 3.0]
methods = ["hog", "lbp"]


# ============================================
# 3. CACHE FITUR GALLERY BERSIH
# ============================================

source_paths = sorted(
    splits["relative_path"].unique()
)

assert len(source_paths) == 236

print("Menyiapkan fitur gallery bersih...")

clean_cache = {
    path: extract_features(dataset_dir / path, sigma=0)
    for path in source_paths
}

print("Gallery bersih siap:", len(clean_cache))


# ============================================
# 4. EKSPERIMEN GAUSSIAN BLUR
# ============================================

query_results = []
ranking_results = []

for sigma in sigmas:

    print(f"\nMEMPROSES SIGMA = {sigma}")

    # Query di-blur; gallery tetap memakai
    # clean_cache tanpa blur.
    blur_cache = {
        path: extract_features(dataset_dir / path, sigma=sigma)
        for path in source_paths
    }

    for round_id in range(1, 5):

        fold = splits[
            splits["round"] == round_id
        ]

        query_df = fold[
            fold["role"] == "query"
        ].sort_values(
            "relative_path"
        ).reset_index(drop=True)

        gallery_df = fold[
            fold["role"] == "gallery"
        ].sort_values(
            "relative_path"
        ).reset_index(drop=True)

        gallery_paths = gallery_df[
            "relative_path"
        ].to_numpy()

        gallery_classes = gallery_df[
            "class_id"
        ].to_numpy()

        assert len(query_df) == 59
        assert len(gallery_df) == 177

        for method in methods:

            query_matrix = np.stack([
                blur_cache[path][method]
                for path in query_df["relative_path"]
            ])

            gallery_matrix = np.stack([
                clean_cache[path][method]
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

                # Tie-breaker sama dengan baseline
                order = np.lexsort((
                    gallery_paths,
                    distances[i]
                ))

                sorted_paths = gallery_paths[order]
                sorted_distances = distances[i, order]
                sorted_classes = gallery_classes[order]

                relevant = (
                    sorted_classes == query["class_id"]
                )

                assert relevant.sum() == 3

                # Precision at 1
                p1 = int(relevant[0])

                # Average Precision at 5
                rel5 = relevant[:5]

                precisions = (
                    np.cumsum(rel5)
                    / np.arange(1, 6)
                )

                ap5 = float(
                    np.sum(precisions * rel5) / 3
                )

                # Posisi gambar relevan pertama
                first_relevant_rank = (
                    int(np.flatnonzero(relevant)[0]) + 1
                )

                # Margin: nonrelevan terdekat
                # dikurangi relevan terdekat
                margin = float(
                    sorted_distances[~relevant].min()
                    - sorted_distances[relevant].min()
                )

                query_results.append({
                    "sigma": sigma,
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

                # Simpan ranking lengkap
                for rank, idx in enumerate(order, start=1):

                    ranking_results.append({
                        "sigma": sigma,
                        "round": round_id,
                        "method": method,
                        "query_path": query["relative_path"],
                        "gallery_path": gallery_paths[idx],
                        "rank": rank,
                        "distance": float(distances[i, idx]),
                        "relevant": bool(
                            gallery_classes[idx]
                            == query["class_id"]
                        )
                    })

            print(
                f"Sigma={sigma} | "
                f"Putaran={round_id} | "
                f"{method.upper()}: selesai"
            )


# ============================================
# 5. VALIDASI JUMLAH HASIL
# ============================================

blur_query = pd.DataFrame(query_results)
blur_ranking = pd.DataFrame(ranking_results)

assert len(blur_query) == 236 * 2 * len(sigmas)
assert len(blur_ranking) == 236 * 177 * 2 * len(sigmas)

assert not blur_query.duplicated(
    ["sigma", "round", "method", "query_path"]
).any()


# ============================================
# 6. COCOKKAN DENGAN BASELINE BERSIH
# ============================================

baseline_keys = [
    "round", "method", "query_path"
]

assert not baseline.duplicated(
    baseline_keys
).any()

clean_reference = baseline[
    baseline_keys + [
        "p_at_1",
        "ap_at_5",
        "first_relevant_rank",
        "margin"
    ]
].rename(columns={
    "p_at_1": "p_at_1_clean",
    "ap_at_5": "ap_at_5_clean",
    "first_relevant_rank": "first_relevant_rank_clean",
    "margin": "margin_clean"
})

transitions = blur_query.merge(
    clean_reference,
    on=baseline_keys,
    how="left",
    validate="many_to_one"
)

assert len(transitions) == len(blur_query)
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

assert not (
    transitions["transition"] == "ERROR"
).any()


# ============================================
# 7. RINGKASAN METRIK DAN TRANSISI
# ============================================

summary_rows = []

for (method, sigma), group in transitions.groupby(
    ["method", "sigma"]
):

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
        "method": method,
        "sigma": sigma,
        "P@1": group["p_at_1"].mean(),
        "mAP@5": group["ap_at_5"].mean(),
        "benar_benar": bb,
        "benar_salah": bs,
        "salah_benar": sb,
        "salah_salah": ss,
        "FTR": ftr
    })

summary = pd.DataFrame(summary_rows).sort_values(
    ["method", "sigma"]
)

# Penyebut FTR harus tetap sesuai
# baseline bersih untuk setiap sigma.
for method, expected in [("hog", 236), ("lbp", 158)]:
    method_rows = summary[summary["method"] == method]
    assert (
        method_rows["benar_benar"]
        + method_rows["benar_salah"]
        == expected
    ).all()

print("\nHASIL EKSPERIMEN GAUSSIAN BLUR")
print(summary.round(4).to_string(index=False))


# ============================================
# 8. SIMPAN HASIL
# ============================================

blur_query.to_csv(
    results_dir / "blur_query_v01.csv",
    index=False,
    encoding="utf-8-sig"
)

blur_ranking.to_csv(
    results_dir / "blur_ranking_v01.csv",
    index=False,
    encoding="utf-8-sig"
)

transitions.to_csv(
    results_dir / "blur_transitions_v01.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    results_dir / "blur_summary_v01.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHASIL DISIMPAN")
print("Total evaluasi query:", len(blur_query))
print("Total baris ranking:", len(blur_ranking))
print("Folder:", results_dir)
