"""Shared image preprocessing and feature extraction.

The previous implementations used different preprocessing orders:
04c blurred before resizing, while 05b resized before blurring. The
research protocol is resize first, then apply Gaussian blur.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def extract_features(image_path, sigma=0.0):
    image_path = Path(image_path)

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

    if sigma > 0:
        gray = cv2.GaussianBlur(
            gray,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

    h = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True
    )

    lbp_image = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    l, _ = np.histogram(
        lbp_image.ravel(),
        bins=np.arange(11)
    )

    l = l.astype(float)
    l /= l.sum()

    assert len(h) == 8100
    assert len(l) == 10
    assert np.isfinite(h).all()
    assert np.isfinite(l).all()
    assert np.linalg.norm(h) > 0
    assert np.linalg.norm(l) > 0

    if image_path.name == "11 Brendhi 1.jpg":
        image_hash = hashlib.sha256(
            gray.tobytes()
        ).hexdigest()[:12]

        hog_hash = hashlib.sha256(
            h.tobytes()
        ).hexdigest()[:12]

        lbp_hash = hashlib.sha256(
            l.tobytes()
        ).hexdigest()[:12]

        print(
            f"TRACE sigma={sigma} | "
            f"image={image_hash} | "
            f"HOG={hog_hash} | "
            f"LBP={lbp_hash}"
        )

    return {"hog": h, "lbp": l}
