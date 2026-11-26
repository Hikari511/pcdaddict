
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from skimage.feature import hog, local_binary_pattern

# Lokasi proyek
project_dir = Path(__file__).resolve().parent.parent

# Membaca pembagian query-gallery
split_path = (
    project_dir
    / "data"
    / "processed"
    / "query_gallery_splits_v01.csv"
)

splits = pd.read_csv(split_path)

# Memilih satu query dari putaran pertama
query_rows = splits[
    (splits["round"] == 1)
    & (splits["role"] == "query")
]

sample = query_rows.iloc[0]

# Mencari file gambar aslinya
image_path = (
    project_dir
    / "data"
    / "raw"
    / "extracted"
    / sample["relative_path"]
)

# Membaca gambar sebagai grayscale
gray = cv2.imread(
    str(image_path),
    cv2.IMREAD_GRAYSCALE
)

if gray is None:
    raise FileNotFoundError(image_path)

# Menyamakan ukuran input
gray = cv2.resize(
    gray,
    (128, 128),
    interpolation=cv2.INTER_AREA
)

# Ekstraksi fitur HOG
hog_features = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    transform_sqrt=False,
    feature_vector=True
)

# Ekstraksi fitur LBP uniform
lbp_image = local_binary_pattern(
    gray,
    P=8,
    R=1,
    method="uniform"
)

# Histogram LBP global, 10 bin
lbp_features, _ = np.histogram(
    lbp_image.ravel(),
    bins=np.arange(11)
)

lbp_features = lbp_features.astype(float)
lbp_features /= lbp_features.sum()

# Pemeriksaan hasil
print("Nama gambar:", image_path.name)
print("Ukuran gambar:", gray.shape)

print("\nHASIL EKSTRAKSI FITUR")
print("Jumlah fitur HOG:", len(hog_features))
print("Jumlah fitur LBP:", len(lbp_features))

print("HOG mengandung NaN:", np.isnan(hog_features).any())
print("LBP mengandung NaN:", np.isnan(lbp_features).any())


from scipy.spatial.distance import cosine

# Folder dataset
dataset_dir = project_dir / "data" / "raw" / "extracted"


def extract_features(relative_path):
    image_path = dataset_dir / relative_path

    gray = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if gray is None:
        raise FileNotFoundError(image_path)

    gray = cv2.resize(
        gray,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    # HOG
    h = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True
    )

    # LBP global
    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    l, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11)
    )

    l = l.astype(float)
    l /= l.sum()

    return h, l


# Gallery dari putaran pertama
gallery_rows = splits[
    (splits["round"] == 1)
    & (splits["role"] == "gallery")
]

results = []

for _, row in gallery_rows.iterrows():

    g_hog, g_lbp = extract_features(
        row["relative_path"]
    )

    # Periksa bahwa fitur tidak kosong
    assert np.linalg.norm(g_hog) > 0
    assert np.linalg.norm(g_lbp) > 0

    results.append({
        "filename": Path(row["relative_path"]).name,
        "class_id": int(row["class_id"]),
        "distance_hog": cosine(hog_features, g_hog),
        "distance_lbp": cosine(lbp_features, g_lbp)
    })

ranking = pd.DataFrame(results)

assert np.isfinite(
    ranking[["distance_hog", "distance_lbp"]]
    .to_numpy()
).all()

query_class = int(sample["class_id"])

# Tampilkan lima hasil teratas tiap metode
for method in ["hog", "lbp"]:

    distance_col = f"distance_{method}"

    top5 = ranking.sort_values(
        [distance_col, "filename"],
        ascending=[True, True],
        kind="mergesort"
    ).head(5).copy()

    top5["relevan"] = (
        top5["class_id"] == query_class
    )

    print(f"\nTOP-5 RETRIEVAL {method.upper()}")

    print(
        top5[
            ["filename", distance_col, "relevan"]
        ].to_string(index=False)
    )

    print(
        "Top-1 benar:",
        bool(top5.iloc[0]["relevan"])
    )


print("\nVALIDASI AP@5 KEDUA METODE")

for method in ["hog", "lbp"]:

    distance_col = f"distance_{method}"

    top5_check = ranking.sort_values(
        [distance_col, "filename"],
        ascending=[True, True],
        kind="mergesort"
    ).head(5)

    relevant_found = 0
    ap5 = 0.0

    for rank, class_id in enumerate(
        top5_check["class_id"],
        start=1
    ):
        if class_id == query_class:
            relevant_found += 1
            ap5 += relevant_found / rank

    # Ada tiga gambar relevan dalam gallery
    ap5 /= 3

    print(f"AP@5 {method.upper()}: {ap5:.4f}")
