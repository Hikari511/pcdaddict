
from pathlib import Path
import numpy as np
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
results_dir = project_dir / "results"

main = pd.read_csv(
    results_dir / "blur_query_v01.csv"
)

spatial = pd.read_csv(
    results_dir / "lbp_spatial_query_v01.csv"
)

df = pd.concat([main, spatial], ignore_index=True)

methods = ["hog", "lbp", "lbp_spatial"]
sigmas = [0.0, 1.0, 2.0, 3.0]

assert len(df) == 236 * 4 * 3
assert df["class_id"].nunique() == 59
assert not df.duplicated(
    ["method", "sigma", "round", "query_path"]
).any()

rng = np.random.default_rng(42)
n_bootstrap = 10000

summary_rows = []

print("\nBOOTSTRAP BERBASIS KELAS")

for metric in ["p_at_1", "ap_at_5"]:

    # Baris: query; kolom: metode dan sigma
    wide = df.pivot(
        index=["class_id", "round", "query_path"],
        columns=["method", "sigma"],
        values=metric
    )

    assert wide.shape == (236, 12)
    assert not wide.isna().any().any()

    # Rata-rata keempat query per kelas
    class_means = wide.groupby(
        level="class_id"
    ).mean().sort_index()

    assert class_means.shape == (59, 12)

    # Mengambil ulang 59 kelas, dengan pengembalian
    samples = rng.integers(
        0, 59,
        size=(n_bootstrap, 59)
    )

    bootstrap_means = (
        class_means.to_numpy()[samples].mean(axis=1)
    )

    for method in methods:
        for sigma in sigmas:

            col = class_means.columns.get_loc(
                (method, sigma)
            )

            estimates = bootstrap_means[:, col]

            lower, upper = np.quantile(
                estimates, [0.025, 0.975]
            )

            point = class_means.iloc[:, col].mean()

            summary_rows.append({
                "metric": metric,
                "method": method,
                "sigma": sigma,
                "estimate": point,
                "ci_lower": lower,
                "ci_upper": upper
            })

    # Perbandingan berpasangan memakai
    # sampel kelas bootstrap yang sama
    comparisons = [
        ("lbp_spatial", 0.0, "lbp", 0.0),
        ("hog", 3.0, "lbp_spatial", 3.0),
        ("hog", 3.0, "hog", 0.0)
    ]

    print(f"\nPERBEDAAN BERPASANGAN: {metric}")

    for m1, s1, m2, s2 in comparisons:

        a = class_means.columns.get_loc((m1, s1))
        b = class_means.columns.get_loc((m2, s2))

        differences = (
            bootstrap_means[:, a]
            - bootstrap_means[:, b]
        )

        lower, upper = np.quantile(
            differences, [0.025, 0.975]
        )

        point = (
            class_means.iloc[:, a].mean()
            - class_means.iloc[:, b].mean()
        )

        print(
            f"{m1} sigma={s1} minus "
            f"{m2} sigma={s2}: "
            f"{point:.4f} "
            f"[{lower:.4f}, {upper:.4f}]"
        )

summary = pd.DataFrame(summary_rows)

print("\nINTERVAL KETIDAKPASTIAN 95%")
print(summary.round(4).to_string(index=False))

output = results_dir / "class_bootstrap_ci_v01.csv"

summary.to_csv(output, index=False)

print("\nHASIL DISIMPAN:", output)
