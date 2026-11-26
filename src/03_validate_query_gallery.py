
from pathlib import Path
import pandas as pd

# 1. Lokasi proyek dan manifest
project_dir = Path(__file__).resolve().parent.parent

manifest_path = (
    project_dir
    / "data"
    / "processed"
    / "manifest_sources_v01.csv"
)

if not manifest_path.exists():
    raise FileNotFoundError(manifest_path)

# 2. Baca data hasil audit
manifest = pd.read_csv(manifest_path)

# 3. Ambil hanya sumber untuk pilot
# Konversi ke string agar tetap aman jika CSV
# membaca True/False sebagai teks.
pilot_mask = (
    manifest["include_pilot"]
    .astype(str)
    .str.lower()
    .eq("true")
)

pilot = manifest.loc[pilot_mask].copy()

print("Jumlah sumber pilot:", len(pilot))
print("Jumlah kelas pilot:", pilot["class_id"].nunique())

assert len(pilot) == 236
assert pilot["class_id"].nunique() == 59

# 4. Membentuk empat putaran query-gallery
all_splits = []

for round_id in range(1, 5):

    query = pilot[
        pilot["source_id"] == round_id
    ].copy()

    gallery = pilot[
        pilot["source_id"] != round_id
    ].copy()

    print(f"\nPUTARAN {round_id}")
    print("Jumlah query:", len(query))
    print("Jumlah gallery:", len(gallery))

    # Pemeriksaan jumlah
    assert len(query) == 59
    assert len(gallery) == 177

    # Menambahkan identitas putaran
    query["round"] = round_id
    gallery["round"] = round_id

    # Menandai peran gambar
    query["role"] = "query"
    gallery["role"] = "gallery"

    all_splits.append(query)
    all_splits.append(gallery)

# 5. Menggabungkan pembagian seluruh putaran
splits = pd.concat(
    all_splits,
    ignore_index=True
)

# 6. Ringkasan pembagian
summary = pd.crosstab(
    splits["round"],
    splits["role"]
)

print("\nHASIL PEMBAGIAN QUERY-GALLERY")
print(summary)

print("\nTotal baris split:", len(splits))

# BELUM FINAL:
# Masih perlu memvalidasi kebocoran data,
# jumlah gambar relevan, dan cakupan query.


print("\nVALIDASI QUERY-GALLERY")

for round_id in range(1, 5):
    fold = splits[splits["round"] == round_id]

    query = fold[fold["role"] == "query"]
    gallery = fold[fold["role"] == "gallery"]

    # Periksa apakah query dan gallery
    # memiliki file dengan isi byte identik
    query_hashes = set(query["sha256"])
    gallery_hashes = set(gallery["sha256"])

    assert query_hashes.isdisjoint(gallery_hashes), (
        f"Duplikasi terdeteksi pada putaran {round_id}"
    )

    # Periksa jumlah gambar relevan per kelas
    gallery_counts = gallery["class_id"].value_counts()

    for class_id in query["class_id"]:
        assert gallery_counts.get(class_id, 0) == 3

    print(f"Putaran {round_id}: LOLOS")


# VALIDASI KEUNIKAN QUERY

query_all = splits[
    splits["role"] == "query"
]

assert len(query_all) == 236

assert not query_all.duplicated(
    ["class_id", "source_id"]
).any()

print("\nVALIDASI KEUNIKAN QUERY: LOLOS")


# MENYIMPAN HASIL SPLIT

output_path = (
    project_dir
    / "data"
    / "processed"
    / "query_gallery_splits_v01.csv"
)

splits.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nSPLIT BERHASIL DISIMPAN")
print("Jumlah baris:", len(splits))
print("Total query:", len(query_all))
print("File:", output_path)
