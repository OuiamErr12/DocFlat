"""Prétraitement du document (personne A, phase 1).

Étapes exposées séparément pour les visualisations :
redimensionnement à ratio constant, niveaux de gris, flou gaussien.
"""

from __future__ import annotations

import cv2
import numpy as np


def resize_keep_ratio(
    image: np.ndarray, max_side: int = 1000
) -> tuple[np.ndarray, float, float]:
    """Réduit l'image pour que le plus grand côté vaille au plus `max_side`.

    Le ratio largeur / hauteur est conservé. Une image déjà plus petite
    n'est pas agrandie.

    Retourne (image_redimensionnée, échelle_x, échelle_y) où
    x_origine = x_travail * échelle_x (idem pour y).
    """
    if image is None or image.size == 0:
        raise ValueError("image vide")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image.copy(), 1.0, 1.0

    scale = max_side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    scale_x = width / float(new_w)
    scale_y = height / float(new_h)
    return resized, scale_x, scale_y


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convertit une image BGR (ou déjà grise) en niveaux de gris."""
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Flou gaussien. `ksize` est forcé à un impair >= 3."""
    ksize = int(ksize)
    if ksize < 3:
        ksize = 3
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def preprocess(
    image: np.ndarray, max_side: int = 1000, blur_ksize: int = 5
) -> dict:
    """Enchaîne les trois étapes et conserve de quoi revenir à l'échelle d'origine."""
    resized, scale_x, scale_y = resize_keep_ratio(image, max_side=max_side)
    gray = to_grayscale(resized)
    blurred = gaussian_blur(gray, ksize=blur_ksize)
    return {
        "resized": resized,
        "gray": gray,
        "blurred": blurred,
        "scale_x": scale_x,
        "scale_y": scale_y,
    }
