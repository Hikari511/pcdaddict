
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from image_features import extract_features

project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "data" / "raw" / "extracted"

splits = pd.read_csv(
    project_dir / "data" / "processed"
    / "query_gallery_splits_v01.csv"
)

# Seluruh 236 gambar sumber yang digunakan
paths = sorted(splits["relative_path"].unique())

assert len(paths) == 236


def get_lbp(path, sigma):
    return extract_features(
        dataset_dir / path,
        sigma=sigma
    )["lbp"]


# Fitur gallery selalu bersih
clean_matrix = np.stack([
    get_lbp(path, sigma=0)
    for path in paths
])


print("\nHISTOGRAM GALLERY BERSIH")

gallery_names = [
    "11 Brendhi 2.jpg",
    "23 Sekar Keben 2.jpg",
    "54 Sari Mulat 3.jpg",
    "54 Sari Mulat 4.jpg"
]

for name in gallery_names:
    matches = [
        i for i, path in enumerate(paths)
        if Path(path).name == name
    ]

    assert len(matches) == 1

    histogram = clean_matrix[matches[0]]

    print(f"\n{name}")
    print("Histogram:", np.round(histogram, 4))
    print("Proporsi bin 4:", round(histogram[4], 4))


print("\nANALISIS SELURUH QUERY")

for sigma in [0, 1, 2, 3]:

    query_matrix = np.stack([
        get_lbp(path, sigma=sigma)
        for path in paths
    ])

    # Distribusi kode LBP bin 4
    bin4 = query_matrix[:, 4]

    # Kemiripan antar seluruh pasangan query
    pairwise = cdist(
        query_matrix,
        query_matrix,
        metric="cosine"
    )

    upper = pairwise[
        np.triu_indices(len(paths), k=1)
    ]

    # Representasi rata-rata query
    centroid = query_matrix.mean(axis=0)

    # Bandingkan dengan seluruh sumber bersih,
    # hanya untuk diagnosis, bukan ranking CBIR fold
    distances = cdist(
        centroid.reshape(1, -1),
        clean_matrix,
        metric="cosine"
    )[0]

    order = np.lexsort((np.array(paths), distances))

    print(f"\nSIGMA = {sigma}")

    print(
        "Bin 4 (mean ± std):",
        f"{bin4.mean():.4f} ± {bin4.std():.4f}"
    )

    print(
        "Jarak cosine antarkuery (mean):",
        f"{upper.mean():.6f}"
    )

    print(
        "Jarak cosine antarkuery (median):",
        f"{np.median(upper):.6f}"
    )

    print("3 gallery terdekat ke centroid query:")

    for idx in order[:3]:
        print(
            Path(paths[idx]).name,
            f"distance={distances[idx]:.6f}"
        )
