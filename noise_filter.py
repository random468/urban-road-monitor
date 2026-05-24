"""
noise_filter.py
================
Frequency-domain low-pass filter with a Gaussian window (softer roll-off
than the hard circular mask used in naive implementations).

Why Gaussian?
  A hard circular mask in the frequency domain creates Gibbs ringing
  artefacts in the spatial domain. A Gaussian window provides a smooth
  transition that suppresses ringing while still attenuating
  high-frequency sensor noise effectively.
"""

import cv2
import numpy as np


def _gaussian_mask(rows: int, cols: int, cutoff: int) -> np.ndarray:
    """
    Build a 2-channel (real, imag) Gaussian low-pass mask.

    Parameters
    ----------
    rows, cols : frame dimensions
    cutoff     : standard deviation of the Gaussian in frequency space
                 (larger → more frequencies retained)

    Returns
    -------
    mask : (rows, cols, 2) float32
    """
    crow, ccol = rows // 2, cols // 2

    u = np.arange(cols) - ccol
    v = np.arange(rows) - crow
    U, V = np.meshgrid(u, v)
    D2   = U ** 2 + V ** 2                     # squared distance from DC

    gauss_1ch = np.exp(-D2 / (2 * cutoff ** 2)).astype(np.float32)
    mask      = np.stack([gauss_1ch, gauss_1ch], axis=-1)  # apply to both channels
    return mask


def gaussian_dft_filter(gray: np.ndarray, cutoff: int = 50) -> np.ndarray:
    """
    Apply Gaussian low-pass filter via DFT to a single-channel image.

    Parameters
    ----------
    gray   : 2-D uint8 grayscale frame
    cutoff : Gaussian σ in the frequency domain (pixels)

    Returns
    -------
    filtered : 2-D uint8 image (same shape as input)
    """
    rows, cols = gray.shape

    dft       = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    mask      = _gaussian_mask(rows, cols, cutoff)
    filtered  = dft_shift * mask

    f_ishift  = np.fft.ifftshift(filtered)
    back      = cv2.idft(f_ishift)
    magnitude = cv2.magnitude(back[:, :, 0], back[:, :, 1])

    cv2.normalize(magnitude, magnitude, 0, 255, cv2.NORM_MINMAX)
    return np.uint8(magnitude)
