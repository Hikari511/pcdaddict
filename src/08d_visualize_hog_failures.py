
from pathlib import Path
import cv2
import pandas as pd
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "data" / "raw" / "extracted"
results_dir = project_dir / "results"
figures_dir = results_dir / "figures"

figures_dir.mkdir(parents=True, exist_ok=True)

failed = pd.read_csv(
    results_dir / "hog_failed_queries_sigma3_v01.csv"
)

ranking = pd.read_csv(
    results_dir / "blur_ranking_v01.csv"
)

ranking = ranking[
    (ranking["method"] == "hog")
    & (ranking["sigma"] == 3.0)
].copy()

# Dua kelas untuk audit visual
target_classes = [37, 51]


def load_image(relative_path, sigma=0):
    image_path = dataset_dir / relative_path

    gray = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if gray is None:
        raise FileNotFoundError(image_path)

    gray = cv2.resize(
        gray, (128, 128),
        interpolation=cv2.INTER_AREA
    )

    if sigma > 0:
        gray = cv2.GaussianBlur(
            gray, (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

    return gray


fig, axes = plt.subplots(
    2, 4, figsize=(14, 7)
)

for row_idx, class_id in enumerate(target_classes):

    # Pilih satu query gagal dari kelas tersebut
    case = failed[
        failed["class_id"] == class_id
    ].sort_values("query_path").iloc[0]

    query_path = case["query_path"]

    # Ranking untuk query dan putaran yang sama
    case_ranks = ranking[
        (ranking["round"] == case["round"])
        & (ranking["query_path"] == query_path)
    ].sort_values("rank")

    assert len(case_ranks) == 177

    wrong_top1 = case_ranks.iloc[0]
    assert wrong_top1["rank"] == 1
    assert not bool(wrong_top1["relevant"])

    # Gallery relevan dengan peringkat tertinggi
    relevant_rows = case_ranks[
        case_ranks["relevant"] == True
    ]

    nearest_relevant = relevant_rows.iloc[0]

    paths = [
        (query_path, 0),
        (query_path, 3),
        (wrong_top1["gallery_path"], 0),
        (nearest_relevant["gallery_path"], 0)
    ]

    titles = [
        "Query bersih",
        "Query blur (σ=3)",
        "Top-1 nonrelevan",
        f"Relevan (rank {int(nearest_relevant['rank'])})"
    ]

    for col_idx, ((path, sigma), title) in enumerate(
        zip(paths, titles)
    ):
        ax = axes[row_idx, col_idx]
        ax.imshow(
            load_image(path, sigma),
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            title + "\n" + Path(path).stem,
            fontsize=9
        )
        ax.axis("off")

    print(
        f"Kelas {class_id}: "
        f"{Path(query_path).name} -> "
        f"{Path(wrong_top1['gallery_path']).name}"
    )

plt.tight_layout()

output_path = (
    figures_dir / "hog_confusion_examples_sigma3.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\nGAMBAR DISIMPAN:", output_path)
