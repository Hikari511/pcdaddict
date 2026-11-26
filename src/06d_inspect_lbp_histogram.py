
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

from image_features import extract_features

project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "data" / "raw" / "extracted"

splits = pd.read_csv(
    project_dir / "data" / "processed"
    / "query_gallery_splits_v01.csv"
)

fold = splits[splits["round"] == 1]


def find_image(filename, role):
    matches = fold[
        (fold["role"] == role)
        & fold["relative_path"].str.endswith(filename)
    ]

    assert len(matches) == 1, filename

    return dataset_dir / matches.iloc[0]["relative_path"]


queries = {
    "Brendhi 1": find_image("11 Brendhi 1.jpg", "query"),
    "Sekar Keben 1": find_image(
        "23 Sekar Keben 1.jpg", "query"
    )
}

galleries = {
    "Brendhi 2": find_image("11 Brendhi 2.jpg", "gallery"),
    "Sekar Keben 2": find_image(
        "23 Sekar Keben 2.jpg", "gallery"
    ),
    "Sari Mulat 4": find_image(
        "54 Sari Mulat 4.jpg", "gallery"
    )
}

# Gallery selalu bersih
gallery_features = {
    name: extract_features(path, sigma=0)["lbp"]
    for name, path in galleries.items()
}

for query_name, query_path in queries.items():

    print(f"\nQUERY: {query_name}")

    for sigma in [0, 1, 2, 3]:

        query_lbp = extract_features(
            query_path, sigma=sigma
        )["lbp"]

        print(f"\nSigma = {sigma}")
        print("Histogram:", np.round(query_lbp, 4))

        for gallery_name, gallery_lbp in gallery_features.items():

            distance = cosine(query_lbp, gallery_lbp)

            print(
                f"  Jarak ke {gallery_name}: "
                f"{distance:.6f}"
            )
