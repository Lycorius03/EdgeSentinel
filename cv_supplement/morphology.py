# EdgeSentinel cv_supplement.morphology: Morphological operators for binary mask cleanup — opening (noise removal), closing (hole filling), and combined clean operation. Target MCU: STM32H743II 480MHz. Created 2026-07-21, last modified 2026-07-21.

import cv2
import numpy as np


class MorphologyOperator:
    # Applies morphological transformations to clean up binary masks.

    def open_mask(self, mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        # Erode then dilate to remove small noise blobs. Args: mask (H,W) uint8 binary 0/255; kernel_size for elliptical structuring element. Returns cleaned binary mask of same shape and dtype.

        kernel = self.get_kernel(kernel_size)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    def close_mask(self, mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        # Dilate then erode to fill small holes inside foreground regions. Args: mask (H,W) uint8 binary 0/255; kernel_size for elliptical structuring element. Returns cleaned binary mask of same shape and dtype.

        kernel = self.get_kernel(kernel_size)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def clean(
        self,
        mask: np.ndarray,
        open_kernel: int = 3,
        close_kernel: int = 5,
    ) -> np.ndarray:
        # Open then close for comprehensive cleanup: opening eliminates salt noise, closing fills pepper noise / small holes. Args: mask (H,W) uint8 binary 0/255; open_kernel for opening step; close_kernel for closing step. Returns cleaned binary mask of same shape and dtype.

        opened = self.open_mask(mask, open_kernel)
        closed = self.close_mask(opened, close_kernel)
        return closed

    def get_kernel(self, size: int) -> np.ndarray:
        # Create an elliptical structuring element of the given size (diameter in pixels, must be >= 1). Returns uint8 kernel matrix of shape (size, size).

        safe_size = max(1, size)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (safe_size, safe_size))
