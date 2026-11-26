
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"
figures_dir = results_dir / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

# Membaca ringkasan hasil eksperimen
main = pd.read_csv(
    results_dir / "blur_summary_v01.csv"
)

spatial = pd.read_csv(
    results_dir / "lbp_spatial_summary_v01.csv"
)

# Gabungkan tiga descriptor
summary = pd.concat(
    [main, spatial],
    ignore_index=True
)

name_map = {
    "hog": "HOG",
    "lbp": "LBP Global",
    "lbp_spatial": "LBP Spatial 4x4"
}

summary["method_name"] = (
    summary["method"].map(name_map)
)

assert summary["method_name"].notna().all()
assert len(summary) == 12
assert not summary.duplicated(
    ["method", "sigma"]
).any()

for method in name_map:
    group = summary[summary["method"] == method]
    assert set(group["sigma"]) == {0.0, 1.0, 2.0, 3.0}

summary = summary.sort_values(
    ["method", "sigma"]
)

# Simpan tabel perbandingan
summary.to_csv(
    results_dir / "comparison_three_descriptors_v01.csv",
    index=False
)

print("\nPERBANDINGAN TIGA DESCRIPTOR")
print(
    summary[
        ["method_name", "sigma", "P@1", "mAP@5", "FTR"]
    ].round(4).to_string(index=False)
)


# =====================================
# FUNGSI PEMBUAT GRAFIK
# =====================================

def make_plot(metric, title, ylabel, filename):

    plt.figure(figsize=(8, 5))

    for method, label in name_map.items():

        group = summary[
            summary["method"] == method
        ].sort_values("sigma")

        plt.plot(
            group["sigma"],
            group[metric],
            marker="o",
            linewidth=2,
            label=label
        )

    plt.title(title)
    plt.xlabel("Gaussian Blur Sigma")
    plt.ylabel(ylabel)
    plt.xticks([0, 1, 2, 3])
    plt.ylim(-0.03, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        figures_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# Grafik utama
make_plot(
    "P@1",
    "Pengaruh Gaussian Blur terhadap P@1",
    "Precision at 1",
    "comparison_p_at_1.png"
)

make_plot(
    "mAP@5",
    "Pengaruh Gaussian Blur terhadap mAP@5",
    "Mean Average Precision at 5",
    "comparison_map_at_5.png"
)

make_plot(
    "FTR",
    "Top-1 Failure Transition Rate",
    "Failure Transition Rate",
    "comparison_ftr.png"
)

print("\nGRAFIK BERHASIL DISIMPAN")
print("Folder:", figures_dir)