"""Interface web de démo DocFlat (soutenance).

    .venv\\Scripts\\streamlit.exe run app.py

Réutilise uniquement les fonctions de A (detection.py) et de B (transform.py) :
aucun traitement n'est réécrit ici, seulement l'affichage.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detection import detect_document_debug, visualization_steps
from transform import (
    destination_points,
    order_points,
    output_size,
    perspective_matrix_numpy,
    perspective_matrix_opencv,
    rectify,
    scan_effect,
)

ROOT = Path(__file__).resolve().parent
EXAMPLE_DIRS = (ROOT / "data" / "demo_perspective", ROOT / "data" / "synthetic")
OUTPUTS = ROOT / "outputs"
FIGURES = (
    ("histogramme_erreurs.png", "Erreur des coins"),
    ("boxplot_iou_niveaux.png", "IoU par niveau de difficulté"),
    ("meilleurs_pires_cas.png", "Meilleurs et pires cas"),
)
CORNER_NAMES = ("TL", "TR", "BR", "BL")
CORNER_LABELS = ("haut-gauche", "haut-droit", "bas-droit", "bas-gauche")
DISPLAY_MAX_SIDE = 1200  # affichage seulement : les calculs restent sur l'image d'origine
METHOD_TEXT = {
    "contour": "plus grand contour quadrilatère (findContours + approxPolyDP)",
    "min_area": "secours : rectangle minimal du plus grand contour",
    "hough": "secours : intersections des droites de Hough",
    "image_border": "secours : bords de l'image",
}


# ----------------------------------------------------------------------------
# Traitements (mis en cache) et utilitaires d'affichage
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=32)
def decode_image(data: bytes) -> np.ndarray | None:
    """Décode des octets d'image en BGR (None si illisible)."""
    array = np.frombuffer(data, dtype=np.uint8)
    if array.size == 0:
        return None
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


@st.cache_data(show_spinner=False, max_entries=32)
def run_detection(data: bytes) -> dict:
    """Détection de A sur l'image d'origine + images des étapes.

    Le temps mesuré est celui du premier calcul (il est conservé dans le cache).
    """
    image = decode_image(data)
    start = time.perf_counter()
    debug = detect_document_debug(image)
    elapsed = time.perf_counter() - start
    steps = visualization_steps(debug)
    return {
        "corners": debug["corners"],
        "method": debug["method"],
        "thresholds": tuple(int(t) for t in debug["thresholds"]),
        "steps": steps,
        "t_detect": elapsed,
    }


def for_display(image: np.ndarray) -> np.ndarray:
    """Copie RGB réduite pour l'affichage (le calcul se fait sur l'original)."""
    height, width = image.shape[:2]
    scale = min(1.0, DISPLAY_MAX_SIDE / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_corners(image: np.ndarray, rect: np.ndarray) -> np.ndarray:
    """Quadrilatère + coins numérotés 1 TL, 2 TR, 3 BR, 4 BL sur une copie BGR."""
    canvas = image.copy()
    size = max(canvas.shape[:2])
    thickness = max(2, size // 400)
    font = max(0.8, size / 850)
    polygon = np.round(rect).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [polygon], True, (0, 200, 0), thickness, cv2.LINE_AA)
    for index, (name, (x, y)) in enumerate(zip(CORNER_NAMES, np.round(rect).astype(int))):
        point = (int(x), int(y))
        cv2.circle(canvas, point, thickness * 4, (0, 0, 255), -1, cv2.LINE_AA)
        label = f"{index + 1} {name}"
        origin = (point[0] + thickness * 5, point[1] + thickness * 8)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                    thickness + 3, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, font, (200, 0, 0),
                    thickness, cv2.LINE_AA)
    return canvas


def png_bytes(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("encodage PNG impossible")
    return buffer.tobytes()


def list_examples() -> list[Path]:
    paths: list[Path] = []
    for folder in EXAMPLE_DIRS:
        if folder.is_dir():
            paths += sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
    return paths


def matrix_frame(matrix: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(matrix, columns=["c1", "c2", "c3"], index=["l1", "l2", "l3"])


# ----------------------------------------------------------------------------
# Barre latérale
# ----------------------------------------------------------------------------
def sidebar() -> dict:
    st.sidebar.header("Source")
    source = st.sidebar.radio("Image à redresser", ("Importer une photo", "Prendre une photo", "Exemple"))
    data: bytes | None = None
    name = "document"
    if source == "Importer une photo":
        upload = st.sidebar.file_uploader("Photo (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
        if upload is not None:
            data, name = upload.getvalue(), Path(upload.name).stem
    elif source == "Prendre une photo":
        shot = st.camera_input("Prendre une photo du document")
        if shot is not None:
            data, name = shot.getvalue(), "photo"
    else:
        examples = list_examples()
        if not examples:
            st.sidebar.warning("Aucun exemple dans data/demo_perspective ni data/synthetic.")
        else:
            choice = st.sidebar.selectbox(
                "Image d'exemple", examples, format_func=lambda p: f"{p.parent.name}/{p.name}"
            )
            data, name = choice.read_bytes(), choice.stem

    st.sidebar.header("Correction")
    method_label = st.sidebar.radio("Matrice de perspective", ("OpenCV", "NumPy (à la main)"))
    scan = st.sidebar.checkbox("Effet scan", value=False)
    block_size = st.sidebar.slider("block_size (impair)", 11, 51, 21, step=2, disabled=not scan)
    c_value = st.sidebar.slider("C", 0, 20, 10, disabled=not scan)
    manual = st.sidebar.checkbox("Corriger les coins à la main", value=False)
    return {
        "data": data,
        "name": name,
        "method": "numpy" if method_label.startswith("NumPy") else "opencv",
        "scan": scan,
        "block_size": block_size,
        "C": c_value,
        "manual": manual,
    }


def manual_inputs(rect: np.ndarray, image_key: str, width: int, height: int) -> np.ndarray:
    """8 champs x, y préremplis avec les coins détectés (ordonnés)."""
    st.sidebar.caption(f"Coins en pixels de l'image d'origine ({width} x {height}).")
    corners = np.zeros((4, 2), np.float32)
    for index, (name, label) in enumerate(zip(CORNER_NAMES, CORNER_LABELS)):
        st.sidebar.markdown(f"**{index + 1} {name}** ({label})")
        col_x, col_y = st.sidebar.columns(2)
        corners[index, 0] = col_x.number_input(
            "x", min_value=0.0, max_value=float(width - 1), value=float(np.clip(rect[index, 0], 0, width - 1)),
            step=1.0, key=f"{image_key}_x{index}",
        )
        corners[index, 1] = col_y.number_input(
            "y", min_value=0.0, max_value=float(height - 1), value=float(np.clip(rect[index, 1], 0, height - 1)),
            step=1.0, key=f"{image_key}_y{index}",
        )
    return corners


# ----------------------------------------------------------------------------
# Onglets
# ----------------------------------------------------------------------------
def demo_tab(options: dict) -> None:
    data = options["data"]
    if data is None:
        st.info("Choisis une image dans la barre latérale : photo importée, photo prise ou exemple.")
        return

    image = decode_image(data)
    if image is None:
        st.error("Image illisible : le fichier n'est pas une image jpg / png valide.")
        return
    height, width = image.shape[:2]
    image_key = hashlib.md5(data).hexdigest()[:12]

    with st.spinner("Détection des coins…"):
        detection = run_detection(data)
    detected = order_points(detection["corners"])
    corners = detected
    if options["manual"]:
        corners = order_points(manual_inputs(detected, image_key, width, height))
        if cv2.contourArea(corners.reshape(-1, 1, 2)) < 1.0:
            st.error("Les 4 coins saisis forment un quadrilatère d'aire nulle : corrige les valeurs.")
            return

    start = time.perf_counter()
    warped, _, rect = rectify(image, corners, method=options["method"])
    scanned = scan_effect(warped, options["block_size"], options["C"]) if options["scan"] else None
    t_correction = time.perf_counter() - start
    t_total = detection["t_detect"] + t_correction

    # --- Images ---
    col_1, col_2 = st.columns(2)
    with col_1:
        st.subheader("1. Image d'origine et coins")
        st.image(for_display(draw_corners(image, rect)), width="stretch")
    with col_2:
        st.subheader("2. Étapes de la détection (A)")
        with st.expander("Étapes de la détection", expanded=False):
            steps = detection["steps"]
            for row_start in range(0, len(steps), 2):
                cols = st.columns(2)
                for col, (label, step) in zip(cols, steps[row_start:row_start + 2]):
                    col.image(for_display(step), caption=label, width="stretch")
        st.caption(f"Méthode retenue : **{detection['method']}** — {METHOD_TEXT.get(detection['method'], '')}. "
                   f"Seuils de Canny : {detection['thresholds'][0]} / {detection['thresholds'][1]}.")

    col_3, col_4 = st.columns(2)
    with col_3:
        st.subheader("3. Document redressé")
        st.image(for_display(warped), width="stretch")
    with col_4:
        st.subheader("4. Effet scan")
        if scanned is not None:
            st.image(for_display(scanned), width="stretch")
        else:
            st.caption("Coche « Effet scan » dans la barre latérale pour l'afficher.")

    # --- Informations ---
    st.divider()
    if detection["method"] == "image_border":
        st.warning("Aucun bord détecté : coins de l'image utilisés. "
                   "Le document est peut-être trop petit (moins de 10 % de l'image) ou déjà plat ; "
                   "coche « Corriger les coins à la main » pour les placer toi-même.")
    else:
        st.success(f"Méthode utilisée par A : **{detection['method']}**")
    if options["manual"]:
        st.info("Coins corrigés à la main (barre latérale).")

    out_w, out_h = output_size(rect)
    info_1, info_2 = st.columns([3, 2])
    with info_1:
        st.markdown("**Coins utilisés (ordonnés)**")
        table = pd.DataFrame(
            {
                "coin": [f"{i + 1} {n}" for i, n in enumerate(CORNER_NAMES)],
                "détecté x": np.round(detected[:, 0], 1),
                "détecté y": np.round(detected[:, 1], 1),
                "utilisé x": np.round(rect[:, 0], 1),
                "utilisé y": np.round(rect[:, 1], 1),
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
    with info_2:
        st.metric("Taille de sortie", f"{out_w} x {out_h} px")
        m_1, m_2 = st.columns(2)
        m_1.metric("Détection", f"{1000 * detection['t_detect']:.0f} ms")
        m_2.metric("Total", f"{1000 * t_total:.0f} ms")
        st.caption("Le temps de détection est celui du premier calcul (résultat mis en cache).")

    st.markdown("**Matrice de perspective**")
    dst = destination_points(out_w, out_h)
    m_opencv = perspective_matrix_opencv(rect, dst)
    m_numpy = perspective_matrix_numpy(rect, dst)
    mat_1, mat_2 = st.columns(2)
    with mat_1:
        st.caption("OpenCV — cv2.getPerspectiveTransform")
        st.dataframe(matrix_frame(m_opencv).style.format("{:.6f}"), width="stretch")
    with mat_2:
        st.caption("NumPy — système 8x8 résolu avec np.linalg.solve")
        st.dataframe(matrix_frame(m_numpy).style.format("{:.6f}"), width="stretch")
    st.caption(f"Écart maximal entre les deux matrices : **{np.abs(m_opencv - m_numpy).max():.2e}** "
               f"(matrice utilisée pour le redressement : {options['method']}).")

    dl_1, dl_2 = st.columns(2)
    dl_1.download_button("Télécharger l'image redressée (PNG)", png_bytes(warped),
                         file_name=f"{options['name']}_redresse.png", mime="image/png")
    if scanned is not None:
        dl_2.download_button("Télécharger la version scan (PNG)", png_bytes(scanned),
                             file_name=f"{options['name']}_scan.png", mime="image/png")


def evaluation_tab() -> None:
    summary = OUTPUTS / "evaluation_summary.md"
    if not summary.exists():
        st.info("Lance d'abord python evaluation.py")
        return
    st.markdown(summary.read_text(encoding="utf-8"))
    for filename, caption in FIGURES:
        path = OUTPUTS / "figures" / filename
        if path.exists():
            st.subheader(caption)
            st.image(str(path), width="stretch" if "cas" not in filename else "content")
        else:
            st.caption(f"Figure absente : outputs/figures/{filename}")


def main() -> None:
    st.set_page_config(page_title="DocFlat", layout="wide")
    st.title("DocFlat — Correction de perspective de documents")
    st.caption("Sujet 11, EMSI — personne A : détection des coins · personne B : correction de perspective")
    options = sidebar()
    tab_demo, tab_eval = st.tabs(["Démo", "Résultats de l'évaluation"])
    with tab_demo:
        try:
            demo_tab(options)
        except Exception as exc:  # noqa: BLE001 - l'interface ne doit jamais planter
            st.error(f"Le traitement a échoué : {type(exc).__name__} : {exc}")
    with tab_eval:
        try:
            evaluation_tab()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Impossible d'afficher les résultats : {type(exc).__name__} : {exc}")


main()
