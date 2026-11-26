
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent

results = pd.read_csv(
    project_dir / "results" / "blur_query_v01.csv"
)

# Pilih query Brendhi 1 pada putaran pertama
brendhi = results[
    (results["round"] == 1)
    & (results["class_id"] == 11)
    & (results["query_path"].str.endswith(
        "11 Brendhi 1.jpg"
    ))
].copy()

assert len(brendhi) == 8

brendhi["top1_name"] = (
    brendhi["top1_path"]
    .apply(lambda p: Path(p).name)
)

print("\nKONSISTENSI PILOT BRENDHI 1")

print(
    brendhi.sort_values(
        ["method", "sigma"]
    )[
        [
            "method",
            "sigma",
            "top1_name",
            "p_at_1",
            "margin"
        ]
    ].to_string(index=False)
)
