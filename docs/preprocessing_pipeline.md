# Shared image preprocessing

`src/04c_evaluate_clean_baseline.py` and
`src/05b_evaluate_blur_all.py` use `src/image_features.py` for image loading,
preprocessing, and HOG/LBP extraction.

## Discovered discrepancy

Before sharing the implementation, the evaluators used different operation
orders:

- `04c` applied Gaussian blur to the original grayscale image, then resized
  it to 128 by 128 pixels.
- `05b` resized the grayscale image to 128 by 128 pixels, then applied
  Gaussian blur.

For sigma values greater than zero, these orders produce different processed
pixels and therefore potentially different HOG/LBP features. For sigma zero,
the blur operation is skipped, so the ordering does not affect the image.

## Agreed protocol

The shared implementation follows this order:

1. Read the image in grayscale.
2. Resize to 128 by 128 using `cv2.INTER_AREA`.
3. Apply Gaussian blur only when `sigma > 0`.
4. Extract HOG and global LBP features from the resulting image.

The `TRACE` hashes in the shared module are calculated from the preprocessed
image and its HOG/LBP vectors.
