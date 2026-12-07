"""Correction de perspective (personne B, phase 3).

À partir des 4 coins livrés par detection.detect_document (non triés) :

1. order_points : remise dans l'ordre haut-gauche, haut-droit, bas-droit, bas-gauche
2. output_size : largeur / hauteur du document redressé
3. matrice de perspective 3x3, avec OpenCV et « à la main » avec NumPy
4. warpPerspective : redressement
5. scan_effect : post-traitement optionnel façon scanner (adaptiveThreshold)

manual_corners permet de cliquer les 4 coins à la main (tests, démo).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# 1. Ordre des coins
# ----------------------------------------------------------------------------
def _order_by_angle(pts: np.ndarray) -> np.ndarray:
    """Tri par angle autour du centre de gravité, puis départ au coin haut-gauche.

    En coordonnées image (y vers le bas), atan2 croissant parcourt les coins
    dans le sens des aiguilles d'une montre : HG (-135°), HD (-45°), BD (45°), BG (135°).
    """
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    # Le coin de plus petite somme x + y devient le premier (haut-gauche).
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def order_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points : haut-gauche, haut-droit, bas-droit, bas-gauche.

    Méthode somme / différence :
    - haut-gauche : plus petite somme x + y ; bas-droit : plus grande somme
    - haut-droit : plus petite différence y - x ; bas-gauche : plus grande différence

    Si un même point est choisi deux fois (document tourné d'environ 45°,
    égalités sur la somme ou la différence), on se replie sur un tri par angle.

    Retour : float32 de forme (4, 2).
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError(f"4 points attendus, reçu {pts.shape}")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()  # y - x
    indexes = [int(np.argmin(s)), int(np.argmin(diff)), int(np.argmax(s)), int(np.argmax(diff))]
    if len(set(indexes)) == 4:
        return pts[indexes].astype(np.float32)
    return _order_by_angle(pts).astype(np.float32)


# ----------------------------------------------------------------------------
# 2. Taille de sortie
# ----------------------------------------------------------------------------
def output_size(rect: np.ndarray) -> tuple[int, int]:
    """(largeur, hauteur) du document redressé, à partir des coins ordonnés.

    Chaque dimension est le maximum des deux côtés opposés, pour ne pas
    perdre de résolution sur le côté le plus éloigné de l'appareil.
    """
    tl, tr, br, bl = np.asarray(rect, dtype=np.float64)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(1, int(round(width))), max(1, int(round(height)))


def destination_points(width: int, height: int) -> np.ndarray:
    """Coins du rectangle de sortie, dans le même ordre que order_points."""
    return np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )


# ----------------------------------------------------------------------------
# 3. Matrice de perspective
# ----------------------------------------------------------------------------
def perspective_matrix_numpy(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homographie 3x3 qui envoie src[i] sur dst[i], calculée « à la main ».

    Modèle : pour un point (x, y) et son image (u, v),

        u = (h11·x + h12·y + h13) / (h31·x + h32·y + 1)
        v = (h21·x + h22·y + h23) / (h31·x + h32·y + 1)

    On fixe h33 = 1 (la matrice est définie à un facteur près) : il reste
    8 inconnues h = (h11, h12, h13, h21, h22, h23, h31, h32).
    Chaque correspondance donne 2 équations linéaires, 4 correspondances
    donnent donc un système carré 8x8 : A·h = b.
    """
    src = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(4, 2)
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        # Équation en u, après multiplication par le dénominateur :
        #   u·(h31·x + h32·y + 1) = h11·x + h12·y + h13
        #   => h11·x + h12·y + h13 + 0 + 0 + 0 - h31·x·u - h32·y·u = u
        A[2 * i] = [x, y, 1, 0, 0, 0, -x * u, -y * u]
        b[2 * i] = u
        # Équation en v, même raisonnement avec la deuxième ligne de H :
        #   0 + 0 + 0 + h21·x + h22·y + h23 - h31·x·v - h32·y·v = v
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -x * v, -y * v]
        b[2 * i + 1] = v
    # Système 8x8 inversible dès que 3 des 4 points ne sont jamais alignés.
    h = np.linalg.solve(A, b)
    # On remet h33 = 1 et on replie le vecteur en matrice 3x3.
    return np.append(h, 1.0).reshape(3, 3)


def perspective_matrix_opencv(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Même homographie, calculée par cv2.getPerspectiveTransform."""
    return cv2.getPerspectiveTransform(
        np.asarray(src, dtype=np.float32).reshape(4, 2),
        np.asarray(dst, dtype=np.float32).reshape(4, 2),
    )


def matrix_gap(src: np.ndarray, dst: np.ndarray) -> float:
    """Écart absolu maximal entre la matrice NumPy et la matrice OpenCV."""
    return float(np.abs(perspective_matrix_numpy(src, dst) - perspective_matrix_opencv(src, dst)).max())


def compare_matrices(src: np.ndarray, dst: np.ndarray) -> float:
    """Affiche les deux matrices et leur écart maximal (attendu : ~1e-6 ou moins)."""
    m_numpy = perspective_matrix_numpy(src, dst)
    m_opencv = perspective_matrix_opencv(src, dst)
    gap = float(np.abs(m_numpy - m_opencv).max())
    with np.printoptions(precision=6, suppress=True):
        print("Matrice NumPy (à la main) :")
        print(m_numpy)
        print("Matrice OpenCV (getPerspectiveTransform) :")
        print(m_opencv)
    print(f"Écart maximal : {gap:.2e}")
    return gap


def apply_homography(matrix: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applique H à des points (N, 2) : coordonnées homogènes puis division par w."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(matrix, np.float64).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


# ----------------------------------------------------------------------------
# 4. Redressement
# ----------------------------------------------------------------------------
def rectify(
    image: np.ndarray, corners: np.ndarray, method: str = "opencv"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Redresse le document et retourne (image_redressée, matrice, coins_ordonnés)."""
    rect = order_points(corners)
    width, height = output_size(rect)
    dst = destination_points(width, height)
    if method == "opencv":
        matrix = perspective_matrix_opencv(rect, dst)
    elif method == "numpy":
        matrix = perspective_matrix_numpy(rect, dst)
    else:
        raise ValueError(f"méthode inconnue : {method!r} (opencv ou numpy)")
    warped = cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return warped, matrix, rect


def warp_document(image: np.ndarray, corners: np.ndarray, method: str = "opencv") -> np.ndarray:
    """Image du document vu de face (order_points + output_size + warpPerspective).

    `method` choisit la matrice : "opencv" (getPerspectiveTransform) ou
    "numpy" (perspective_matrix_numpy).
    """
    return rectify(image, corners, method)[0]


# ----------------------------------------------------------------------------
# 5. Post-traitement : effet scan
# ----------------------------------------------------------------------------
def scan_effect(image: np.ndarray, block_size: int = 21, C: int = 10) -> np.ndarray:
    """Rendu noir et blanc façon scanner.

    Niveaux de gris, léger débruitage (flou médian 3x3), puis seuillage
    adaptatif gaussien : chaque pixel est comparé à la moyenne pondérée de
    son voisinage `block_size` x `block_size`, moins `C`. Les ombres et les
    variations d'éclairage sont ainsi compensées localement.
    """
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(image, code)
    else:
        gray = image.copy()
    block_size = max(3, int(block_size))
    if block_size % 2 == 0:
        block_size += 1
    denoised = cv2.medianBlur(gray, 3)
    return cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C
    )


# ----------------------------------------------------------------------------
# Coins cliqués à la main
# ----------------------------------------------------------------------------
def _screen_size() -> tuple[int, int]:
    """Taille de l'écran (Windows), sinon une valeur prudente."""
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:  # noqa: BLE001 - hors Windows
        return 1280, 800


def manual_corners(image: np.ndarray, window: str = "Cliquer les 4 coins") -> np.ndarray:
    """Fenêtre OpenCV : cliquer 4 coins du document.

    Clic gauche : ajoute un coin (4 au maximum). Touche r : recommencer.
    Entrée : valider (une fois les 4 coins posés). Échap : annuler.
    L'image est réduite si elle dépasse l'écran ; les coins sont remis
    à l'échelle d'origine.

    Retour : float32 (4, 2), dans l'ordre des clics (à passer à order_points).
    """
    screen_w, screen_h = _screen_size()
    height, width = image.shape[:2]
    scale = min(1.0, 0.85 * screen_w / width, 0.80 * screen_h / height)
    shown = image if scale == 1.0 else cv2.resize(
        image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
    )
    if shown.ndim == 2:
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    points: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            canvas = shown.copy()
            for index, point in enumerate(points):
                cv2.circle(canvas, point, 6, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, str(index + 1), (point[0] + 8, point[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            if len(points) >= 2:
                cv2.polylines(canvas, [np.array(points, np.int32)], len(points) == 4,
                              (0, 200, 0), 2, cv2.LINE_AA)
            message = "Entree: valider  r: recommencer" if len(points) == 4 else \
                f"Coin {len(points) + 1}/4  (r: recommencer, Echap: annuler)"
            cv2.putText(canvas, message, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, message, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("r"), ord("R")):
                points.clear()
            elif key in (13, 10) and len(points) == 4:
                break
            elif key == 27:
                raise RuntimeError("sélection des coins annulée")
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("fenêtre fermée avant la validation des 4 coins")
    finally:
        cv2.destroyWindow(window)
    return (np.array(points, dtype=np.float32) / scale).astype(np.float32)


# ----------------------------------------------------------------------------
# Auto-test
# ----------------------------------------------------------------------------
def _self_test() -> None:
    print("== order_points sur les 24 permutations de coins mélangés")
    expected = np.array([[120, 80], [900, 130], [860, 760], [90, 700]], np.float32)
    for perm in itertools.permutations(range(4)):
        assert np.allclose(order_points(expected[list(perm)]), expected), perm
    print("  OK (24/24)")

    print("== order_points sur un carré tourné de 45° (repli sur le tri par angle)")
    diamond = np.array([[50, 100], [0, 50], [100, 50], [50, 0]], np.float32)
    ordered = order_points(diamond)
    print(f"  {ordered.tolist()}")
    assert len({tuple(p) for p in ordered.tolist()}) == 4
    assert cv2.contourArea(ordered.reshape(-1, 1, 2)) > 0  # sens horaire en coordonnées image

    print("== compare_matrices (coins réels de demo_strong)")
    src = order_points(np.array([[220, 70], [1080, 60], [1120, 820], [90, 700]], np.float32))
    width, height = output_size(src)
    dst = destination_points(width, height)
    gap = compare_matrices(src, dst)
    assert gap < 1e-5, gap
    reprojection = np.abs(apply_homography(perspective_matrix_numpy(src, dst), src) - dst).max()
    print(f"  Erreur de reprojection des 4 coins (NumPy) : {reprojection:.2e} px")

    print("== warp d'une image de data/demo_perspective")
    from detection import detect_document  # import local : seulement pour l'auto-test

    demo = ROOT / "data" / "demo_perspective" / "demo_strong.png"
    page_path = ROOT / "data" / "test_images" / "scan_500.png"  # page utilisée par A
    image = cv2.imread(str(demo))
    if image is None:
        print(f"  {demo} introuvable, étape ignorée")
        return
    corners = detect_document(image)
    out_dir = ROOT / "outputs" / "corrected" / "selftest"
    out_dir.mkdir(parents=True, exist_ok=True)
    page = cv2.imread(str(page_path), cv2.IMREAD_GRAYSCALE)
    for method in ("opencv", "numpy"):
        warped = warp_document(image, corners, method=method)
        cv2.imwrite(str(out_dir / f"demo_strong_{method}.jpg"), warped)
        line = f"  {method}: sortie {warped.shape[1]}x{warped.shape[0]}"
        if page is not None:
            # Comparaison avec la page d'origine (avant mise en perspective par A).
            gray = cv2.cvtColor(cv2.resize(warped, page.shape[::-1], interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            line += f", écart moyen avec la page d'origine {np.abs(gray.astype(float) - page).mean():.1f} niveaux de gris"
        print(line)
    a = warp_document(image, corners, "opencv").astype(int)
    b = warp_document(image, corners, "numpy").astype(int)
    print(f"  Écart max OpenCV / NumPy sur l'image redressée : {np.abs(a - b).max()} niveau(x) de gris")
    cv2.imwrite(str(out_dir / "demo_strong_scan.jpg"), scan_effect(warp_document(image, corners)))
    print(f"  Images écrites dans {out_dir}")
    print("Auto-test terminé : OK")


if __name__ == "__main__":
    _self_test()
