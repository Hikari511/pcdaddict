from pathlib import Path
import numpy as np
from scipy.spatial.distance import cosine

from image_features import extract_features
from lbp_spatial_features import extract_lbp_spatial


project_dir = Path(__file__).resolve().parent.parent

dataset_dir = (
    project_dir / "data" / "raw" / "extracted"
    / "Batik Nitik 960" / "Batik Nitik 960 Images"
)


# ======================================
# UJI SATU QUERY
# ======================================

query_path = dataset_dir / "11 Brendhi 1.jpg"

gallery_paths = {
    "Brendhi 2": dataset_dir / "11 Brendhi 2.jpg",
    "Sekar Keben 2": dataset_dir / "23 Sekar Keben 2.jpg",
    "Sari Mulat 4": dataset_dir / "54 Sari Mulat 4.jpg"
}

gallery_spatial = {
    name: extract_lbp_spatial(path, sigma=0)[1]
    for name, path in gallery_paths.items()
}

print("\nVALIDASI LBP SPATIAL 4x4")

for sigma in [0, 1, 2, 3]:

    global_hist, spatial = extract_lbp_spatial(
        query_path,
        sigma=sigma
    )

    # Harus sama dengan LBP Global lama
    existing_lbp = extract_features(
        query_path,
        sigma=sigma
    )["lbp"]

    assert np.allclose(
        global_hist,
        existing_lbp,
        atol=1e-12
    )

    print(f"\nSIGMA = {sigma}")
    print("Global LBP: 10 fitur (cocok)")
    print("Spatial LBP:", spatial.shape)

    for name, gallery_feature in gallery_spatial.items():

        distance = cosine(
            spatial,
            gallery_feature
        )

        print(
            f"  Jarak ke {name}: "
            f"{distance:.6f}"
        )