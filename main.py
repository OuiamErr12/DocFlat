"""Pipeline complet et traitement par lot (personne B, phase 3).

    python main.py --image photo.jpg [--scan] [--manual] [--show]
    python main.py --batch dossier1 [dossier2 ...] [--scan]

Pour chaque image : lecture -> detect_document (A) ou coins cliqués ->
order_points -> warpPerspective -> effet scan optionnel.
Sorties dans outputs/corrected/ : <nom>.jpg et la planche <nom>_compare.jpg.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from detection import detect_document_debug
from transform import manual_corners, order_points, rectify, scan_effect

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_OUT = Path("outputs") / "corrected"
CORNER_LABELS = ("HG", "HD", "BD", "BG")
# La détection de A renvoie les bords de l'image quand elle ne trouve aucun
# document (scan déjà plat, ou document qui occupe moins de 10 % de l'image).
FALLBACK_WARNING = (
    "Attention : aucun contour de document trouvé, l'image entière est utilisée "
    "(normal pour un scan déjà plat ; sur une photo, le document est peut-être trop petit). "
    "Essayez --manual pour cliquer les coins."
)


def read_image(path: Path) -> np.ndarray | None:
    """Lit une image en BGR, y compris avec des accents dans le chemin (Windows).

    cv2.imread ne gère pas les chemins non ASCII sous Windows : on lit les
    octets avec NumPy puis on décode avec cv2.imdecode. None si illisible.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray, quality: int = 92) -> None:
    """Écrit une image (chemins avec accents acceptés)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"encodage impossible : {path}")
    buffer.tofile(str(path))


def process_image(
    image: np.ndarray,
    scan: bool = False,
    corners: np.ndarray | None = None,
    method: str = "opencv",
) -> dict:
    """Pipeline complet sur une image BGR.

    Si `corners` est fourni (coins cliqués), la détection de A est sautée.
    Retourne corners (non triés), rect (ordonnés), warped, result (warped ou
    effet scan), matrix, detection (méthode de A ou "manual") et les temps en secondes.
    """
    start = time.perf_counter()
    if corners is None:
        debug = detect_document_debug(image)
        corners = debug["corners"]
        detection = debug["method"]
    else:
        detection = "manual"
    t_detect = time.perf_counter() - start

    warped, matrix, rect = rectify(image, corners, method=method)
    result = scan_effect(warped) if scan else warped
    t_total = time.perf_counter() - start
    return {
        "corners": np.asarray(corners, np.float32),
        "rect": rect,
        "warped": warped,
        "result": result,
        "matrix": matrix,
        "detection": detection,
        "t_detect": t_detect,
        "t_total": t_total,
    }


def _bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def draw_corners(image: np.ndarray, rect: np.ndarray, color=(0, 200, 0)) -> np.ndarray:
    """Dessine le quadrilatère ordonné et nomme les coins HG, HD, BD, BG."""
    canvas = _bgr(image).copy()
    thickness = max(2, int(round(max(canvas.shape[:2]) / 400)))
    polygon = np.round(rect).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [polygon], True, color, thickness, cv2.LINE_AA)
    font_scale = max(0.5, max(canvas.shape[:2]) / 1500)
    for label, (x, y) in zip(CORNER_LABELS, np.round(rect).astype(int)):
        cv2.circle(canvas, (int(x), int(y)), thickness * 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, label, (int(x) + 8, int(y) + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 0, 0), thickness, cv2.LINE_AA)
    return canvas


def compare_board(image: np.ndarray, out: dict, height: int = 700) -> np.ndarray:
    """Planche avant / après : image d'origine avec coins, puis résultat."""
    left = draw_corners(image, out["rect"])
    right = _bgr(out["result"])

    def fit(tile: np.ndarray) -> np.ndarray:
        scale = height / tile.shape[0]
        return cv2.resize(tile, (max(1, int(tile.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)

    left, right = fit(left), fit(right)
    gap = np.full((height, 12, 3), 255, np.uint8)
    board = np.hstack([left, gap, right])
    banner = np.zeros((32, board.shape[1], 3), np.uint8)
    cv2.putText(banner, f"avant (detection : {out['detection']})", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(banner, "apres", (left.shape[1] + 20, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, board])


def save_outputs(name: str, image: np.ndarray, out: dict, out_dir: Path) -> Path:
    """Écrit <nom>.jpg (résultat) et <nom>_compare.jpg (avant / après)."""
    target = out_dir / f"{name}.jpg"
    write_image(target, out["result"])
    write_image(out_dir / f"{name}_compare.jpg", compare_board(image, out))
    return target


def show(board: np.ndarray, title: str = "DocFlat") -> None:
    """Affiche une image réduite à l'écran ; une touche pour fermer."""
    scale = min(1.0, 1400 / board.shape[1], 800 / board.shape[0])
    shown = cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else board
    cv2.imshow(title, shown)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_single(path: Path, scan: bool, manual: bool, display: bool, out_dir: Path) -> int:
    image = read_image(path)
    if image is None:
        print(f"Image illisible : {path}")
        return 1
    corners = manual_corners(image) if manual else None
    out = process_image(image, scan=scan, corners=corners)
    target = save_outputs(path.stem, image, out, out_dir)
    print(f"Détection : {out['detection']}")
    if out["detection"] == "image_border":
        print(FALLBACK_WARNING)
    print("Coins ordonnés (HG, HD, BD, BG) :", np.round(out["rect"].astype(np.float64), 1).tolist())
    print(f"Taille de sortie : {out['warped'].shape[1]}x{out['warped'].shape[0]}")
    print(f"Temps : {1000 * out['t_total']:.1f} ms (dont détection {1000 * out['t_detect']:.1f} ms)")
    print(f"Écrit : {target} et {target.with_name(target.stem + '_compare.jpg')}")
    if display:
        show(compare_board(image, out))
    return 0


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def run_batch(folders: list[Path], scan: bool, out_dir: Path) -> int:
    """Traite tous les .jpg / .jpeg / .png des dossiers, sans jamais s'arrêter sur une erreur."""
    processed = 0
    failures: list[str] = []
    times: list[float] = []
    methods: dict[str, int] = {}
    for folder in folders:
        if not folder.is_dir():
            print(f"Dossier introuvable, ignoré : {folder}")
            continue
        paths = list_images(folder)
        print(f"{folder} : {len(paths)} image(s)")
        for path in paths:
            image = read_image(path)
            if image is None:
                print(f"  illisible : {path.name}")
                failures.append(str(path))
                continue
            try:
                out = process_image(image, scan=scan)
                save_outputs(path.stem, image, out, out_dir / folder.name)
            except Exception as exc:  # noqa: BLE001 - on signale et on continue
                print(f"  échec : {path.name} ({type(exc).__name__}: {exc})")
                failures.append(str(path))
                continue
            processed += 1
            times.append(out["t_total"])
            methods[out["detection"]] = methods.get(out["detection"], 0) + 1

    total = processed + len(failures)
    print("\n=== Résumé ===")
    print(f"Images trouvées : {total}")
    print(f"Traitées        : {processed}")
    print(f"Échecs          : {len(failures)}")
    if times:
        print(f"Temps moyen     : {1000 * float(np.mean(times)):.1f} ms / image")
        print(f"Méthodes de A   : {methods}")
        if methods.get("image_border"):
            print(f"  dont {methods['image_border']} image(s) sans contour trouvé "
                  "(image entière utilisée : normal pour un scan plat, à vérifier sur une photo)")
        print(f"Résultats dans  : {out_dir}")
    elif total == 0:
        print("Aucune image à traiter (dossier vide ?).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="DocFlat : redressement de documents (personne B)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="une image à redresser")
    source.add_argument("--batch", type=Path, nargs="+", help="un ou plusieurs dossiers d'images")
    parser.add_argument("--scan", action="store_true", help="effet scan noir et blanc (adaptiveThreshold)")
    parser.add_argument("--manual", action="store_true", help="cliquer les 4 coins au lieu de la détection")
    parser.add_argument("--show", action="store_true", help="afficher la planche avant / après")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="dossier de sortie")
    args = parser.parse_args()

    if args.image is not None:
        raise SystemExit(run_single(args.image, args.scan, args.manual, args.show, args.out))
    if args.manual or args.show:
        print("--manual et --show ne s'utilisent qu'avec --image ; ignorés en mode --batch.")
    raise SystemExit(run_batch(args.batch, args.scan, args.out))


if __name__ == "__main__":
    main()
