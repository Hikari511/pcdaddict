from pathlib import Path
import cv2
import numpy as np
from skimage.feature import local_binary_pattern


def extract_lbp_spatial(image_path, sigma=0):

    gray = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if gray is None:
        raise FileNotFoundError(image_path)

    # Preprocessing sama dengan eksperimen utama
    gray = cv2.resize(
        gray,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    if sigma > 0:
        gray = cv2.GaussianBlur(
            gray,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

    # LBP dihitung pada seluruh gambar
    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    # Histogram global sebagai pemeriksaan
    global_hist = np.histogram(
        lbp.ravel(),
        bins=np.arange(11)
    )[0].astype(float)

    global_hist /= global_hist.sum()

    # Histogram untuk setiap wilayah 32x32
    histograms = []

    for row in range(4):
        for col in range(4):

            patch = lbp[
                row * 32:(row + 1) * 32,
                col * 32:(col + 1) * 32
            ]

            hist = np.histogram(
                patch.ravel(),
                bins=np.arange(11)
            )[0].astype(float)

            hist /= hist.sum()
            histograms.append(hist)

    spatial = np.concatenate(histograms)

    assert spatial.shape == (160,)
    assert np.isfinite(spatial).all()
    assert np.isclose(spatial.sum(), 16.0)

    return global_hist, spatial
