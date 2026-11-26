from pathlib import Path

# Menentukan lokasi folder utama proyek
project_dir = Path(__file__).resolve().parent.parent

# Lokasi dataset yang sudah diekstrak
dataset_dir = project_dir / "data" / "raw" / "extracted"

# Pastikan folder dataset tersedia
if not dataset_dir.exists():
    raise FileNotFoundError(
        f"Folder dataset tidak ditemukan: {dataset_dir}"
    )

# Mencari seluruh file JPG dalam folder dan subfolder
image_files = sorted(
    p for p in dataset_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
)

print("Jumlah gambar:", len(image_files))

print("\nContoh 10 nama file:")
for path in image_files[:10]:
    print(path.name)

# Menyimpan ID kelas yang ditemukan
class_ids = set()

# Memisahkan gambar sumber dan versi rotasi
source_files = []
rotation_files = []

for path in image_files:
    # Mengambil ID kelas dari awal nama file
    class_id = int(path.name.split(maxsplit=1)[0])
    class_ids.add(class_id)

    # Memeriksa apakah gambar merupakan versi rotasi
    if "_rotate_" in path.stem:
        rotation_files.append(path)
    else:
        source_files.append(path)

print("\nHASIL AUDIT STRUKTUR")
print("Jumlah kelas:", len(class_ids))
print("Jumlah gambar sumber:", len(source_files))
print("Jumlah gambar rotasi:", len(rotation_files))
print("Total:", len(source_files) + len(rotation_files))

import hashlib
from collections import defaultdict

# Mengelompokkan gambar sumber berdasarkan hash
hash_groups = defaultdict(list)

for path in source_files:
    file_bytes = path.read_bytes()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    hash_groups[file_hash].append(path.name)

# Mengambil kelompok yang berisi lebih dari satu file
duplicate_groups = [
    names
    for names in hash_groups.values()
    if len(names) > 1
]

print("\nHASIL AUDIT DUPLIKASI")
print("Gambar sumber:", len(source_files))
print("Hash unik:", len(hash_groups))
print("Kelompok duplikasi:", len(duplicate_groups))

for i, group in enumerate(duplicate_groups, start=1):
    print(f"\nKelompok duplikat {i}:")

    for filename in group:
        print(" -", filename)

from collections import Counter

source_counts = Counter(
    int(path.name.split(maxsplit=1)[0])
    for path in source_files
)

print("\nPEMERIKSAAN JUMLAH SUMBER PER KELAS")
print("Minimum:", min(source_counts.values()))
print("Maksimum:", max(source_counts.values()))

invalid_classes = {
    class_id: count
    for class_id, count in source_counts.items()
    if count != 4
}

print("Kelas dengan jumlah tidak sesuai:", invalid_classes)

import re
import pandas as pd

rows = []

for path in source_files:

    # Mengambil ID kelas, nama motif, dan nomor sumber
    match = re.fullmatch(
        r"(\d+)\s+(.+?)\s+([1-4])",
        path.stem
    )

    if match is None:
        raise ValueError(
            f"Nama file tidak sesuai pola: {path.name}"
        )

    class_id = int(match.group(1))
    motif_name = " ".join(match.group(2).split())
    source_id = int(match.group(3))

    # Menghitung hash sumber
    file_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    rows.append({
        "relative_path": path.relative_to(dataset_dir).as_posix(),
        "class_id": class_id,
        "motif_name": motif_name,
        "source_id": source_id,
        "sha256": file_hash
    })

# Mengubah kumpulan data menjadi tabel
manifest = pd.DataFrame(rows)

manifest = manifest.sort_values(
    ["class_id", "source_id"]
)

# Menghitung berapa file yang mempunyai hash sama
manifest["duplicate_count"] = (
    manifest.groupby("sha256")["sha256"]
    .transform("size")
)

# Menandai kelas yang digunakan dalam pilot
manifest["include_pilot"] = (
    manifest["class_id"] != 48
)

# Validasi sebelum menyimpan
assert len(manifest) == 240
assert manifest["class_id"].nunique() == 60
assert manifest["sha256"].nunique() == 237
assert not manifest.duplicated(
    ["class_id", "source_id"]
).any()

# Menyimpan manifest
output_dir = project_dir / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "manifest_sources_v01.csv"

manifest.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nHASIL DATASET MANIFEST")
print("Total sumber:", len(manifest))
print("Jumlah kelas:", manifest["class_id"].nunique())
print("Jumlah sumber unik:", manifest["sha256"].nunique())
print("Sumber untuk pilot:", manifest["include_pilot"].sum())
print("File tersimpan:", output_path)