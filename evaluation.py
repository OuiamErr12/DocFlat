"""Évaluation du pipeline (personne B, phase 4).

Les 50 images de data/test_images sont des scans déjà plats : elles n'ont
pas de perspective et donc pas de vérité terrain utile. On fabrique un jeu
synthétique dont on connaît les vrais coins : chaque page est collée en
perspective sur un fond 1200x900 (detection.make_perspective_demo de A),
avec des coins aléatoires répartis en 4 niveaux de difficulté.

    python evaluation.py [--n 50] [--seed 0]

Sorties :
- data/synthetic/*.png et data/synthetic/ground_truth.csv
- outputs/evaluation.csv (une ligne par image)
- outputs/evaluation_summary.md (tableaux)
- outputs/figures/ (histogramme, boxplot, meilleurs / pires cas)
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np

from detection import detect_document, make_perspective_demo
from main import process_image, read_image, write_image
from transform import (
    apply_homography,
    destination_points,
    order_points,
    output_size,
    perspective_matrix_numpy,
    perspective_matrix_opencv,
    warp_document,
)

ROOT = Path(__file__).resolve().parent
PAGES_DIR = ROOT / "data" / "test_images"
SYNTH_DIR = ROOT / "data" / "synthetic"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

CANVAS_W, CANVAS_H = 1200, 900  # taille du fond de make_perspective_demo
MARGIN = 15  # px laissés entre le document et le bord du fond
LEVELS = ("leger", "fort", "rotation", "petit")
IOU_THRESHOLDS = (0.80, 0.90, 0.95)
MAIN_THRESHOLD = 0.90

# Paramètres des niveaux :
#   hauteur : hauteur de la page en fraction de la hauteur du fond
#   angle : rotation en degrés (rotation_min > 0 impose un angle minimal)
#   perspective : raccourcissement d'un côté (effet d'inclinaison du téléphone)
#   jitter : bruit sur chaque coin, en fraction de la hauteur de la page
LEVEL_PARAMS = {
    "leger": {"hauteur": (0.70, 0.85), "angle": (0, 5), "perspective": (0.00, 0.08), "jitter": 0.015},
    "fort": {"hauteur": (0.65, 0.85), "angle": (0, 8), "perspective": (0.18, 0.32), "jitter": 0.03},
    "rotation": {"hauteur": (0.55, 0.70), "angle": (15, 30), "perspective": (0.00, 0.08), "jitter": 0.015},
    "petit": {"hauteur": (0.28, 0.42), "angle": (0, 12), "perspective": (0.00, 0.12), "jitter": 0.02},
}

# Couleurs des figures : texte, série principale, puis réel / prédit.
INK = "#191919"
INK_2 = "#666666"
BLUE = "#257de0"
ORANGE = "#f47230"


# ----------------------------------------------------------------------------
# Jeu synthétique
# ----------------------------------------------------------------------------
def random_quad(rng: np.random.Generator, level: str, aspect: float) -> np.ndarray:
    """Coins réalistes (HG, HD, BD, BG de la page) pour un niveau de difficulté.

    Rectangle au ratio de la page, un côté raccourci (perspective), bruit
    sur les coins, rotation, puis placement aléatoire dans le fond.
    `aspect` = largeur / hauteur de la page.
    """
    p = LEVEL_PARAMS[level]
    for _ in range(200):
        height = rng.uniform(*p["hauteur"]) * CANVAS_H
        width = height * aspect
        quad = np.array(
            [[-width / 2, -height / 2], [width / 2, -height / 2],
             [width / 2, height / 2], [-width / 2, height / 2]],
            dtype=np.float64,
        )
        # Perspective : un des 4 côtés est raccourci vers son milieu.
        shrink = rng.uniform(*p["perspective"])
        side = int(rng.integers(4))
        a, b = side, (side + 1) % 4
        middle = (quad[a] + quad[b]) / 2
        quad[a] = middle + (quad[a] - middle) * (1 - shrink)
        quad[b] = middle + (quad[b] - middle) * (1 - shrink)
        quad += rng.normal(0, p["jitter"] * height, size=quad.shape)
        angle = math.radians(rng.uniform(*p["angle"]) * rng.choice([-1, 1]))
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        quad = quad @ rotation.T
        low = MARGIN - quad.min(axis=0)
        high = np.array([CANVAS_W, CANVAS_H]) - MARGIN - quad.max(axis=0)
        if np.any(low > high):
            continue
        quad += rng.uniform(low, high)
        quad = quad.astype(np.float32)
        if cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            return quad
    raise RuntimeError(f"impossible de tirer un quadrilatère pour le niveau {level}")


def generate_synthetic(n: int, seed: int) -> list[dict]:
    """Crée n images en perspective + ground_truth.csv. Graine fixe = jeu reproductible."""
    pages = sorted(PAGES_DIR.glob("*.png"))
    if not pages:
        raise SystemExit(f"Aucune page dans {PAGES_DIR}")
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    for old in SYNTH_DIR.glob("*.png"):
        old.unlink()
    rng = np.random.default_rng(seed)
    samples = []
    for index in range(n):
        page_path = pages[index % len(pages)]
        page = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
        level = LEVELS[index % len(LEVELS)]
        dst = random_quad(rng, level, page.shape[1] / page.shape[0])
        scene = make_perspective_demo(page, dst, seed=seed * 1000 + index)
        name = f"{index:03d}_{level}_{page_path.stem}.png"
        cv2.imwrite(str(SYNTH_DIR / name), scene)
        samples.append({"fichier": name, "niveau": level, "page": page_path.name, "gt": dst})

    with open(SYNTH_DIR / "ground_truth.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fichier", "niveau", "page", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"])
        for sample in samples:
            writer.writerow([sample["fichier"], sample["niveau"], sample["page"],
                             *[f"{v:.2f}" for v in sample["gt"].ravel()]])
    return samples


# ----------------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------------
def corner_errors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Distance en px entre coins correspondants (order_points des deux côtés)."""
    return np.linalg.norm(order_points(pred) - order_points(gt), axis=1)


def quad_iou(pred: np.ndarray, gt: np.ndarray, shape: tuple[int, int]) -> float:
    """IoU de deux quadrilatères, par masques remplis (précision 1/16 px)."""
    masks = []
    for quad in (pred, gt):
        mask = np.zeros(shape, np.uint8)
        points = np.round(order_points(quad) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [points], 1, lineType=cv2.LINE_8, shift=4)
        masks.append(mask.astype(bool))
    union = np.logical_or(*masks).sum()
    return float(np.logical_and(*masks).sum() / union) if union else 0.0


def page_difference(image: np.ndarray, corners: np.ndarray, page_gray: np.ndarray) -> float:
    """Écart moyen (niveaux de gris) entre le document redressé et la page d'origine."""
    warped = warp_document(image, corners)
    resized = cv2.resize(warped, (page_gray.shape[1], page_gray.shape[0]), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return float(np.abs(gray.astype(np.float32) - page_gray).mean())


def matrix_gaps(rect: np.ndarray) -> tuple[float, float]:
    """Écart NumPy / OpenCV : (max des coefficients, max en px sur les coins projetés)."""
    dst = destination_points(*output_size(rect))
    m_numpy = perspective_matrix_numpy(rect, dst)
    m_opencv = perspective_matrix_opencv(rect, dst)
    coef = float(np.abs(m_numpy - m_opencv).max())
    pixels = float(np.abs(apply_homography(m_numpy, rect) - apply_homography(m_opencv, rect)).max())
    return coef, pixels


def evaluate(samples: list[dict]) -> list[dict]:
    rows = []
    for sample in samples:
        image = read_image(SYNTH_DIR / sample["fichier"])
        gt = sample["gt"]
        start = time.perf_counter()
        pred = detect_document(image)
        t_detect = time.perf_counter() - start
        out = process_image(image, scan=True)  # pipeline complet : détection + warp + effet scan
        rect = order_points(pred)
        errors = corner_errors(pred, gt)
        gap_coef, gap_px = matrix_gaps(rect)
        page_gray = cv2.imread(str(PAGES_DIR / sample["page"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        rows.append({
            "fichier": sample["fichier"],
            "niveau": sample["niveau"],
            "methode_A": out["detection"],
            "erreur_px": float(errors.mean()),
            "erreur_max_px": float(errors.max()),
            "iou": quad_iou(pred, gt, image.shape[:2]),
            "t_detect_ms": 1000 * t_detect,
            "t_pipeline_ms": 1000 * out["t_total"],
            "ecart_matrices": gap_coef,
            "ecart_matrices_px": gap_px,
            "ecart_page_pred": page_difference(image, pred, page_gray),
            "ecart_page_reel": page_difference(image, gt, page_gray),
            "_pred": pred,
            "_gt": gt,
        })
        print(f"  {sample['fichier']:<32} {out['detection']:<13} "
              f"err {rows[-1]['erreur_px']:7.2f} px  IoU {rows[-1]['iou']:.3f}")
    return rows


# ----------------------------------------------------------------------------
# Résumés
# ----------------------------------------------------------------------------
def summarize(rows: list[dict]) -> dict:
    iou = np.array([r["iou"] for r in rows])
    err = np.array([r["erreur_px"] for r in rows])
    summary = {"n": len(rows)}
    for threshold in IOU_THRESHOLDS:
        summary[f"reussite_{threshold:.2f}"] = float((iou >= threshold).mean())
    summary.update({
        "erreur_moy": float(err.mean()),
        "erreur_med": float(np.median(err)),
        "erreur_max": float(err.max()),
        "iou_moy": float(iou.mean()),
        "iou_min": float(iou.min()),
        "t_detect": float(np.mean([r["t_detect_ms"] for r in rows])),
        "t_pipeline": float(np.mean([r["t_pipeline_ms"] for r in rows])),
        "ecart_matrices_max": float(max(r["ecart_matrices"] for r in rows)),
        "ecart_matrices_px": float(max(r["ecart_matrices_px"] for r in rows)),
        "ecart_page_pred": float(np.mean([r["ecart_page_pred"] for r in rows])),
        "ecart_page_reel": float(np.mean([r["ecart_page_reel"] for r in rows])),
    })
    return summary


def _pct(value: float) -> str:
    return f"{100 * value:.0f} %"


def _group_table(rows: list[dict], key: str, order: list[str]) -> list[str]:
    lines = [
        f"| {key} | n | réussite IoU≥0.80 | IoU≥0.90 | IoU≥0.95 | erreur moy. (px) | IoU moy. | temps pipeline (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for value in order:
        group = [r for r in rows if r[key] == value]
        if not group:
            continue
        s = summarize(group)
        lines.append(
            f"| {value} | {s['n']} | {_pct(s['reussite_0.80'])} | {_pct(s['reussite_0.90'])} | "
            f"{_pct(s['reussite_0.95'])} | {s['erreur_moy']:.2f} | {s['iou_moy']:.3f} | {s['t_pipeline']:.0f} |"
        )
    return lines


def write_outputs(rows: list[dict], n: int, seed: int) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = [k for k in rows[0] if not k.startswith("_")]
    with open(OUT_DIR / "evaluation.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()
                             if not k.startswith("_")})

    s = summarize(rows)
    methods = sorted({r["methode_A"] for r in rows})
    md = [
        "# Évaluation DocFlat",
        "",
        f"Jeu synthétique : {n} images 1200x900 (graine {seed}), pages de `data/test_images` "
        "mises en perspective par `detection.make_perspective_demo`, vrais coins connus. "
        f"Réussite = IoU ≥ {MAIN_THRESHOLD:.2f} entre le quadrilatère détecté et le vrai.",
        "",
        "## Résultats globaux",
        "",
        "| indicateur | valeur |",
        "|---|---:|",
        f"| images | {s['n']} |",
        f"| réussite IoU ≥ 0.80 | {_pct(s['reussite_0.80'])} |",
        f"| **réussite IoU ≥ 0.90** | **{_pct(s['reussite_0.90'])}** |",
        f"| réussite IoU ≥ 0.95 | {_pct(s['reussite_0.95'])} |",
        f"| erreur moyenne des coins | {s['erreur_moy']:.2f} px |",
        f"| erreur médiane des coins | {s['erreur_med']:.2f} px |",
        f"| pire erreur moyenne (une image) | {s['erreur_max']:.2f} px |",
        f"| IoU moyenne | {s['iou_moy']:.3f} |",
        f"| IoU minimale | {s['iou_min']:.3f} |",
        f"| temps moyen detect_document | {s['t_detect']:.0f} ms |",
        f"| temps moyen pipeline complet (détection + warp + effet scan) | {s['t_pipeline']:.0f} ms |",
        f"| écart max matrice NumPy / OpenCV (coefficients) | {s['ecart_matrices_max']:.1e} |",
        f"| même écart, en px sur les coins projetés | {s['ecart_matrices_px']:.1e} px |",
        f"| écart page redressée / page d'origine (coins détectés) | {s['ecart_page_pred']:.1f} niveaux de gris |",
        f"| même écart avec les vrais coins (référence) | {s['ecart_page_reel']:.1f} niveaux de gris |",
        "",
        "## Par niveau de difficulté",
        "",
        *_group_table(rows, "niveau", list(LEVELS)),
        "",
        "## Par méthode de détection de A",
        "",
        *_group_table(rows, "methode_A", methods),
        "",
        "Figures : `outputs/figures/`. Détail par image : `outputs/evaluation.csv`.",
        "",
    ]
    (OUT_DIR / "evaluation_summary.md").write_text("\n".join(md), encoding="utf-8")
    return s


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK_2})

    # Histogramme des erreurs moyennes de coins, sur les détections réussies :
    # les échecs (centaines de px) écraseraient l'échelle, on les compte dans le titre.
    ok = np.array([r["erreur_px"] for r in rows if r["iou"] >= MAIN_THRESHOLD])
    failed = len(rows) - len(ok)
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(ok):
        bins = np.linspace(0, max(1.0, float(np.ceil(ok.max() * 2) / 2)), 21)
        ax.hist(ok, bins=bins, color=BLUE, edgecolor="white", linewidth=2)
        ax.axvline(float(np.median(ok)), color=INK_2, linestyle="--", linewidth=1)
        ax.text(float(np.median(ok)), ax.get_ylim()[1] * 0.95, f"médiane {np.median(ok):.2f} px ",
                color=INK_2, fontsize=9, va="top", ha="right")
    ax.set_xlabel("erreur moyenne des 4 coins (px)")
    ax.set_ylabel("nombre d'images")
    ax.set_title(f"Erreur des coins sur les {len(ok)} détections réussies (IoU ≥ {MAIN_THRESHOLD:.2f})"
                 + (f"\n{failed} échec(s) non affiché(s), erreur > 100 px" if failed else ""),
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "histogramme_erreurs.png", dpi=150)
    plt.close(fig)

    # Boxplot des IoU par niveau.
    data = [[r["iou"] for r in rows if r["niveau"] == level] for level in LEVELS]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(
        data, tick_labels=[f"{lvl}\n(n={len(d)})" for lvl, d in zip(LEVELS, data)], widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE, "linewidth": 1.5},
        medianprops={"color": BLUE, "linewidth": 2},
        whiskerprops={"color": BLUE}, capprops={"color": BLUE},
        flierprops={"marker": "o", "markersize": 6, "markerfacecolor": BLUE, "markeredgecolor": "white"},
    )
    ax.axhline(MAIN_THRESHOLD, color=INK_2, linestyle="--", linewidth=1)
    ax.text(4.45, MAIN_THRESHOLD, f" seuil {MAIN_THRESHOLD:.2f}", va="center", color=INK_2, fontsize=9)
    ax.set_ylabel("IoU détecté / réel")
    ax.set_title("IoU par niveau de difficulté", loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "boxplot_iou_niveaux.png", dpi=150)
    plt.close(fig)

    # Grille : 3 meilleurs et 3 pires cas.
    ranked = sorted(rows, key=lambda r: (-r["iou"], r["erreur_px"]))
    cases = [("meilleur", r) for r in ranked[:3]] + [("pire", r) for r in ranked[-3:][::-1]]
    fig, axes = plt.subplots(len(cases), 2, figsize=(10, 3.4 * len(cases)),
                             gridspec_kw={"width_ratios": [4, 2]})
    for (kind, row), (ax_img, ax_out) in zip(cases, axes):
        image = read_image(SYNTH_DIR / row["fichier"])
        ax_img.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        for quad, color, label, style in ((row["_gt"], BLUE, "réel", "-"), (row["_pred"], ORANGE, "détecté", "--")):
            closed = np.vstack([order_points(quad), order_points(quad)[:1]])
            ax_img.plot(closed[:, 0], closed[:, 1], style, color=color, linewidth=2, label=label)
            ax_img.plot(closed[:4, 0], closed[:4, 1], "o", color=color, markersize=6,
                        markeredgecolor="white", markeredgewidth=1.5)
        ax_img.set_title(f"{kind} : {row['fichier']}  ({row['niveau']}, {row['methode_A']})\n"
                         f"erreur {row['erreur_px']:.2f} px, IoU {row['iou']:.3f}",
                         loc="left", fontsize=9, color=INK)
        ax_img.legend(loc="lower right", fontsize=8, frameon=True)
        ax_out.imshow(cv2.cvtColor(warp_document(image, row["_pred"]), cv2.COLOR_BGR2RGB))
        ax_out.set_title("redressé", loc="left", fontsize=9, color=INK)
        for ax in (ax_img, ax_out):
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "meilleurs_pires_cas.png", dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation DocFlat sur un jeu synthétique avec vérité terrain")
    parser.add_argument("--n", type=int, default=50, help="nombre d'images synthétiques")
    parser.add_argument("--seed", type=int, default=0, help="graine aléatoire")
    args = parser.parse_args()
    if args.n < 1:
        raise SystemExit("--n doit être >= 1")

    print(f"Génération de {args.n} images synthétiques (graine {args.seed}) dans {SYNTH_DIR}")
    samples = generate_synthetic(args.n, args.seed)
    print("Évaluation :")
    rows = evaluate(samples)
    s = write_outputs(rows, args.n, args.seed)
    make_figures(rows)

    print("\n=== Résumé ===")
    print("Réussite IoU ≥ 0.80 / 0.90 / 0.95 : "
          f"{_pct(s['reussite_0.80'])} / {_pct(s['reussite_0.90'])} / {_pct(s['reussite_0.95'])}")
    print(f"Erreur moyenne des coins : {s['erreur_moy']:.2f} px (médiane {s['erreur_med']:.2f})")
    print(f"IoU moyenne : {s['iou_moy']:.3f} (min {s['iou_min']:.3f})")
    print(f"Temps moyen : detect_document {s['t_detect']:.0f} ms, pipeline {s['t_pipeline']:.0f} ms")
    print(f"Écart max matrices NumPy / OpenCV : {s['ecart_matrices_max']:.1e} "
          f"(soit {s['ecart_matrices_px']:.1e} px sur les coins)")
    print(f"Écrit : {OUT_DIR / 'evaluation.csv'}, {OUT_DIR / 'evaluation_summary.md'}, {FIG_DIR}")


if __name__ == "__main__":
    main()
