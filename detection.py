"""Détection des 4 coins d'un document (personne A, phases 1 et 2).

Contrat livré à la personne B :

    detect_document(image) -> coins float32 de forme (4, 2)

Les coordonnées sont (x, y) à l'échelle de l'image d'origine, dans l'ordre
du contour (pas encore triées). B les remet dans l'ordre avec order_points.

Pipeline :
1. redimensionnement, niveaux de gris, flou gaussien
2. contours Canny (plusieurs paires de seuils)
3. lignes de Hough (HoughLinesP), utilisées en secours et pour la visualisation
4. plus grand contour quadrilatère (findContours + approxPolyDP)
5. secours : rectangle min. du plus grand contour, puis lignes de Hough,
   puis bords de l'image si le document occupe tout le cadre
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from preprocessing import preprocess

# Paires (seuil bas, seuil haut) essayées. La première qui isole
# un vrai bord de page est retenue ; sinon on passe à la suivante.
CANNY_PAIRS = ((50, 150), (40, 120), (75, 200), (30, 100))

# Un quadrilatère est accepté comme page s'il s'appuie sur des contours
# continus, ou si l'intérieur et l'extérieur ont un contraste net.
MIN_AREA_RATIO = 0.10
MAX_AREA_RATIO = 0.97
MIN_EDGE_SUPPORT = 0.55
MIN_CONTRAST_WITH_SUPPORT = 60.0
MIN_SUPPORT_WITH_CONTRAST = 0.40
# Un bloc de texte laisse des contours dehors (le reste de la page).
# Le fond autour d'une vraie feuille est presque vide de contours.
MAX_OUTSIDE_EDGE_DENSITY = 0.03


def canny_edges(blurred: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Contours de Canny. `low` et `high` sont les deux seuils d'hystérésis."""
    return cv2.Canny(blurred, int(low), int(high))


def hough_lines(
    edges: np.ndarray,
    threshold: int | None = None,
    min_line_length: int | None = None,
    max_line_gap: int | None = None,
) -> np.ndarray:
    """Segments de droite (HoughLinesP), forme (N, 4) : x1, y1, x2, y2.

    Tableau vide de forme (0, 4) s'il n'y a aucune ligne.
    """
    height, width = edges.shape[:2]
    short = min(height, width)
    if threshold is None:
        threshold = max(40, int(short * 0.08))
    if min_line_length is None:
        min_line_length = max(30, int(short * 0.12))
    if max_line_gap is None:
        max_line_gap = max(10, int(short * 0.02))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=int(threshold),
        minLineLength=int(min_line_length),
        maxLineGap=int(max_line_gap),
    )
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    return np.asarray(lines, dtype=np.int32).reshape(-1, 4)


def _close_edges(edges: np.ndarray) -> np.ndarray:
    """Relie les bords de page fragmentés sans engloutir tout le texte."""
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)


def _edge_support(edges: np.ndarray, quad: np.ndarray) -> float:
    """Part du périmètre du quadrilatère qui tombe sur un contour."""
    thick = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    border = np.zeros(edges.shape[:2], np.uint8)
    polygon = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(border, [polygon], isClosed=True, color=255, thickness=3)
    hits = border > 0
    if not np.any(hits):
        return 0.0
    return float((thick[hits] > 0).mean())


def _page_contrast(gray: np.ndarray, quad: np.ndarray) -> float:
    """Écart absolu de niveau de gris entre l'intérieur et l'extérieur."""
    height, width = gray.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    polygon = np.round(quad).astype(np.int32)
    if not cv2.isContourConvex(polygon.reshape(-1, 1, 2)):
        return 0.0
    cv2.fillConvexPoly(mask, polygon, 255)
    inside = gray[mask > 0]
    outside = gray[mask == 0]
    if inside.size < 50 or outside.size < 50:
        return 0.0
    return abs(float(inside.mean()) - float(outside.mean()))


def _accept_quad(gray: np.ndarray, edges: np.ndarray, quad: np.ndarray) -> tuple[float, float, float] | None:
    """Retourne (ratio d'aire, contraste, support) si le quad ressemble à une page."""
    height, width = gray.shape[:2]
    polygon = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(polygon):
        return None
    area = cv2.contourArea(polygon)
    ratio = area / float(height * width)
    if ratio < MIN_AREA_RATIO or ratio > MAX_AREA_RATIO:
        return None
    support = _edge_support(edges, quad)
    contrast = _page_contrast(gray, quad)
    strong_border = support >= MIN_EDGE_SUPPORT
    strong_contrast = contrast >= MIN_CONTRAST_WITH_SUPPORT and support >= MIN_SUPPORT_WITH_CONTRAST
    if not (strong_border or strong_contrast):
        return None
    mask = np.zeros(gray.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    outside = edges[mask == 0]
    if outside.size == 0 or float((outside > 0).mean()) > MAX_OUTSIDE_EDGE_DENSITY:
        return None
    return ratio, contrast, support


def _quads_from_contours(closed: np.ndarray) -> list[np.ndarray]:
    """Quadrilatères convexes approximés sur les plus grands contours."""
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
    quads: list[np.ndarray] = []
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        if peri < 1:
            continue
        for epsilon in (0.015, 0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(contour, epsilon * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(approx.reshape(4, 2).astype(np.float32))
                break
    return quads


def _largest_contour(closed: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _line_abc(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float]:
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    norm = math.hypot(a, b) or 1.0
    return a / norm, b / norm, c / norm


def _intersect(
    line_a: tuple[float, float, float], line_b: tuple[float, float, float]
) -> tuple[float, float] | None:
    a1, b1, c1 = line_a
    a2, b2, c2 = line_b
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return float(x), float(y)


def _quad_from_hough(lines: np.ndarray, shape: tuple[int, int]) -> np.ndarray | None:
    """Construit un quadrilatère à partir des 4 droites extrêmes de Hough.

    Les segments sont regroupés en deux orientations (côtés « horizontaux »
    et « verticaux » du document). On garde, pour chaque orientation, les
    deux droites les plus éloignées, puis leurs intersections.
    """
    if lines.shape[0] < 4:
        return None
    height, width = shape
    records = []
    for x1, y1, x2, y2 in lines:
        angle = math.atan2(float(y2 - y1), float(x2 - x1)) % math.pi
        length = math.hypot(float(x2 - x1), float(y2 - y1))
        records.append((angle, length, _line_abc(x1, y1, x2, y2)))
    # Deux directions dominantes : la plus longue, puis la plus orthogonale.
    dominant = max(records, key=lambda item: item[1])[0]

    def angular_distance(a: float, b: float) -> float:
        d = abs(a - b) % math.pi
        return min(d, math.pi - d)

    group_a = [rec for rec in records if angular_distance(rec[0], dominant) <= math.radians(25)]
    group_b = [rec for rec in records if angular_distance(rec[0], dominant) >= math.radians(55)]
    if len(group_a) < 2 or len(group_b) < 2:
        return None

    def outermost(group: list) -> tuple:
        # Offset signé : les deux droites de c le plus petit et le plus grand.
        ordered = sorted(group, key=lambda rec: rec[2][2])
        return ordered[0][2], ordered[-1][2]

    h1, h2 = outermost(group_a)
    v1, v2 = outermost(group_b)
    points = []
    for horizontal in (h1, h2):
        for vertical in (v1, v2):
            point = _intersect(horizontal, vertical)
            if point is None:
                return None
            points.append(point)
    quad = np.array(points, dtype=np.float32)
    margin_x = 0.15 * width
    margin_y = 0.15 * height
    if np.any(quad[:, 0] < -margin_x) or np.any(quad[:, 0] > width + margin_x):
        return None
    if np.any(quad[:, 1] < -margin_y) or np.any(quad[:, 1] > height + margin_y):
        return None
    return quad


def _image_corners(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape[:2]
    return np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )


def _to_original(quad: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    corners = quad.astype(np.float32).copy()
    corners[:, 0] *= scale_x
    corners[:, 1] *= scale_y
    return corners


def detect_document_debug(image: np.ndarray, max_side: int = 1000) -> dict:
    """Même détection que `detect_document`, avec les images intermédiaires.

    Clés : corners (4, 2) float32 à l'échelle d'origine, method, et les
    étapes resized / gray / blurred / edges / lines / closed.
    """
    steps = preprocess(image, max_side=max_side)
    gray = steps["gray"]
    blurred = steps["blurred"]
    scale_x = steps["scale_x"]
    scale_y = steps["scale_y"]

    chosen = None
    chosen_edges = None
    chosen_lines = None
    chosen_closed = None
    # On mémorise la première paire de seuils pour la visualisation
    # même si elle ne fournit pas le quadrilatère retenu.
    first_edges = None
    first_lines = None
    first_closed = None

    for low, high in CANNY_PAIRS:
        edges = canny_edges(blurred, low, high)
        lines = hough_lines(edges)
        closed = _close_edges(edges)
        if first_edges is None:
            first_edges, first_lines, first_closed = edges, lines, closed
        for quad in _quads_from_contours(closed):
            score = _accept_quad(gray, edges, quad)
            if score is None:
                continue
            ratio, contrast, support = score
            # Le plus grand quadrilatère valide est le bord externe de la page.
            rank = (ratio, support, contrast)
            if chosen is None or rank > chosen[0]:
                chosen = (rank, quad, "contour", edges, lines, closed, (low, high))

    method = "image_border"
    quad_work = None
    edges = first_edges
    lines = first_lines
    closed = first_closed
    thresholds = CANNY_PAIRS[0]

    if chosen is not None:
        _, quad_work, method, edges, lines, closed, thresholds = chosen
    else:
        # Secours 1 : rectangle orienté du plus grand contour, s'il a un vrai bord.
        contour = _largest_contour(first_closed)
        if contour is not None and cv2.contourArea(contour) > MIN_AREA_RATIO * gray.size:
            box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)
            if _accept_quad(gray, first_edges, box) is not None:
                quad_work = box
                method = "min_area"
        # Secours 2 : intersections des droites de Hough extrêmes.
        if quad_work is None:
            hough_quad = _quad_from_hough(first_lines, gray.shape[:2])
            if hough_quad is not None and _accept_quad(gray, first_edges, hough_quad) is not None:
                quad_work = hough_quad
                method = "hough"
        # Secours 3 : le document occupe tout le cadre (scans plein cadre).
        if quad_work is None:
            quad_work = _image_corners(gray.shape[:2])
            method = "image_border"

    corners = _to_original(quad_work, scale_x, scale_y)
    return {
        "corners": corners,
        "method": method,
        "thresholds": thresholds,
        "resized": steps["resized"],
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "lines": lines,
        "closed": closed,
        "quad_work": quad_work,
        "scale_x": scale_x,
        "scale_y": scale_y,
    }


def detect_document(image: np.ndarray) -> np.ndarray:
    """Détecte les 4 coins du document.

    Paramètres
    ----------
    image :
        Image BGR (cv2.imread) ou niveaux de gris, à son échelle d'origine.

    Retour
    ------
    coins :
        float32, forme (4, 2). Coordonnées (x, y) dans l'image d'origine.
    """
    return detect_document_debug(image)["corners"]


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def draw_lines(image: np.ndarray, lines: np.ndarray, color=(0, 0, 255)) -> np.ndarray:
    canvas = _to_bgr(image)
    for x1, y1, x2, y2 in lines:
        cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 1, cv2.LINE_AA)
    return canvas


def draw_quad(image: np.ndarray, quad: np.ndarray, color=(0, 180, 0)) -> np.ndarray:
    canvas = _to_bgr(image)
    polygon = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [polygon], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    for index, (x, y) in enumerate(np.round(quad).astype(int)):
        cv2.circle(canvas, (int(x), int(y)), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(index),
            (int(x) + 6, int(y) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def visualization_steps(debug: dict) -> list[tuple[str, np.ndarray]]:
    """Images BGR des étapes, prêtes à être enregistrées ou montées."""
    quad = debug["quad_work"]
    return [
        ("01_resized", _to_bgr(debug["resized"])),
        ("02_gray", _to_bgr(debug["gray"])),
        ("03_blur", _to_bgr(debug["blurred"])),
        ("04_canny", _to_bgr(debug["edges"])),
        ("05_hough", draw_lines(debug["resized"], debug["lines"])),
        ("06_quad", draw_quad(debug["resized"], quad)),
    ]


def save_montage(steps: list[tuple[str, np.ndarray]], path: Path, method: str) -> None:
    """Assemble les 6 étapes en une planche 2×3."""
    tiles = []
    for label, image in steps:
        tile = image.copy()
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(
            tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)
    height = max(tile.shape[0] for tile in tiles)
    width = max(tile.shape[1] for tile in tiles)

    def pad(tile: np.ndarray) -> np.ndarray:
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[: tile.shape[0], : tile.shape[1]] = tile
        return canvas

    tiles = [pad(tile) for tile in tiles]
    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:])
    board = np.vstack([row1, row2])
    cv2.putText(
        board,
        f"methode: {method}",
        (8, board.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), board)


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Ordre TL, TR, BR, BL. Utilisé seulement pour mesurer l'erreur de test."""
    pts = np.asarray(pts, np.float32)
    rect = np.zeros((4, 2), np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _mean_corner_error(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.linalg.norm(_order_points(pred) - _order_points(gt), axis=1).mean())


def make_perspective_demo(page: np.ndarray, dst: np.ndarray, seed: int = 0) -> np.ndarray:
    """Colle une page sur un fond texturé, avec la perspective `dst` (4, 2)."""
    height, width = 900, 1200
    rng = np.random.default_rng(seed)
    background = np.full((height, width, 3), 45, np.uint8)
    noise = rng.integers(0, 35, (height, width, 1), dtype=np.uint8)
    background = cv2.GaussianBlur(
        (background.astype(np.int16) + noise), (21, 21), 0
    ).clip(0, 255).astype(np.uint8)
    page_h, page_w = page.shape[:2]
    src = np.array(
        [[0, 0], [page_w - 1, 0], [page_w - 1, page_h - 1], [0, page_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(page, matrix, (width, height))
    mask = cv2.warpPerspective(np.full((page_h, page_w), 255, np.uint8), matrix, (width, height))
    alpha = (cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0)[..., None]
    return (warped.astype(np.float32) * alpha + background.astype(np.float32) * (1.0 - alpha)).astype(
        np.uint8
    )


def _load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def extract_test_images(archive: Path, dest: Path, count: int = 50) -> list[Path]:
    """Prélève `count` images réparties sur la liste de test du zip."""
    import json
    import zipfile

    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = json.loads(bundle.read("scan_doc_rotation/test_list.json"))
        if len(names) > count:
            indexes = np.linspace(0, len(names) - 1, count).round().astype(int)
            names = [names[i] for i in indexes]
        saved = []
        for name in names:
            target = dest / name
            target.write_bytes(bundle.read(f"scan_doc_rotation/images/{name}"))
            saved.append(target)
    return saved


def _run(data_dir: Path, out_dir: Path, archive: Path | None) -> None:
    images_dir = data_dir / "test_images"
    demo_dir = data_dir / "demo_perspective"
    if archive is not None and (not images_dir.exists() or not any(images_dir.glob("*.png"))):
        saved = extract_test_images(archive, images_dir, count=50)
        print(f"{len(saved)} images de test extraites dans {images_dir}")

    pages = sorted(images_dir.glob("*.png"))
    if pages:
        demo_dir.mkdir(parents=True, exist_ok=True)
        page = _load_bgr(pages[0])
        demos = {
            "demo_mild": np.array([[150, 100], [1000, 140], [960, 780], [180, 740]], np.float32),
            "demo_strong": np.array([[220, 70], [1080, 60], [1120, 820], [90, 700]], np.float32),
            "demo_small": np.array([[400, 250], [850, 220], [900, 720], [360, 740]], np.float32),
            "demo_rotated": np.array([[280, 160], [980, 300], [840, 820], [120, 600]], np.float32),
        }
        print("Erreur moyenne des coins sur les démos en perspective :")
        for index, (name, dst) in enumerate(demos.items()):
            scene = make_perspective_demo(page, dst, seed=index + 1)
            scene_path = demo_dir / f"{name}.png"
            cv2.imwrite(str(scene_path), scene)
            pred = detect_document(scene)
            error = _mean_corner_error(pred, dst)
            print(f"  {name}: {error:.2f} px")
            debug = detect_document_debug(scene)
            save_montage(
                visualization_steps(debug),
                out_dir / "demo" / f"{name}.jpg",
                debug["method"],
            )

    paths = sorted(images_dir.glob("*.png")) + sorted(demo_dir.glob("*.png"))
    if not paths:
        raise SystemExit(
            "Aucune image. Passe --archive vers archive.zip ou remplis data/test_images."
        )

    counts: dict[str, int] = {}
    summary_lines = ["fichier,methode,seuil_bas,seuil_haut"]
    for path in paths:
        image = _load_bgr(path)
        debug = detect_document_debug(image)
        method = debug["method"]
        counts[method] = counts.get(method, 0) + 1
        low, high = debug["thresholds"]
        group = "demo" if path.parent == demo_dir else "scans"
        save_montage(
            visualization_steps(debug),
            out_dir / group / f"{path.stem}.jpg",
            method,
        )
        summary_lines.append(f"{path.name},{method},{low},{high}")

    summary = out_dir / "resume.csv"
    summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("Méthodes :", counts)
    print(f"Planches écrites dans {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Détection des coins d'un document (personne A)")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("/Users/wiam/Downloads/archive.zip"),
        help="Zip scan_doc_rotation, utilisé seulement si data/test_images est vide",
    )
    args = parser.parse_args()
    archive = args.archive if args.archive.exists() else None
    _run(args.data, args.out, archive)


if __name__ == "__main__":
    main()
