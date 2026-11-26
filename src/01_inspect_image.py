from pathlib import Path
import cv2

# Lokasi gambar yang ingin diperiksa
image_path = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "extracted"
    / "Batik Nitik 960"
    / "Batik Nitik 960 Images"
    / "48 Sekar Jeruk 1.jpg"
)

# Membaca citra
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(
        f"Gambar tidak ditemukan: {image_path}"
    )

print("Ukuran matriks:", image.shape)
print("Tipe data:", image.dtype)
print("Intensitas minimum:", image.min())
print("Intensitas maksimum:", image.max())

# Konversi BGR menjadi grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("\nSETELAH GRAYSCALE")
print("Ukuran matriks:", gray.shape)
print("Tipe data:", gray.dtype)
print("Intensitas minimum:", gray.min())
print("Intensitas maksimum:", gray.max())

# Resize citra grayscale menjadi 128 x 128
resized = cv2.resize(
    gray,
    (128, 128),
    interpolation=cv2.INTER_AREA
)

print("\nSETELAH RESIZE")
print("Ukuran matriks:", resized.shape)
print("Tipe data:", resized.dtype)
print("Intensitas minimum:", resized.min())
print("Intensitas maksimum:", resized.max())