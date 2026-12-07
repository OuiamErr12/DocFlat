# Évaluation DocFlat

Jeu synthétique : 50 images 1200x900 (graine 0), pages de `data/test_images` mises en perspective par `detection.make_perspective_demo`, vrais coins connus. Réussite = IoU ≥ 0.90 entre le quadrilatère détecté et le vrai.

## Résultats globaux

| indicateur | valeur |
|---|---:|
| images | 50 |
| réussite IoU ≥ 0.80 | 76 % |
| **réussite IoU ≥ 0.90** | **76 %** |
| réussite IoU ≥ 0.95 | 76 % |
| erreur moyenne des coins | 146.82 px |
| erreur médiane des coins | 1.36 px |
| pire erreur moyenne (une image) | 658.58 px |
| IoU moyenne | 0.771 |
| IoU minimale | 0.040 |
| temps moyen detect_document | 106 ms |
| temps moyen pipeline complet (détection + warp + effet scan) | 112 ms |
| écart max matrice NumPy / OpenCV (coefficients) | 3.6e-05 |
| même écart, en px sur les coins projetés | 3.2e-05 px |
| écart page redressée / page d'origine (coins détectés) | 53.8 niveaux de gris |
| même écart avec les vrais coins (référence) | 13.0 niveaux de gris |

## Par niveau de difficulté

| niveau | n | réussite IoU≥0.80 | IoU≥0.90 | IoU≥0.95 | erreur moy. (px) | IoU moy. | temps pipeline (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| leger | 13 | 100 % | 100 % | 100 % | 1.20 | 0.995 | 146 |
| fort | 13 | 100 % | 100 % | 100 % | 1.27 | 0.994 | 130 |
| rotation | 12 | 100 % | 100 % | 100 % | 1.48 | 0.994 | 116 |
| petit | 12 | 0 % | 0 % | 0 % | 607.57 | 0.066 | 52 |

## Par méthode de détection de A

| methode_A | n | réussite IoU≥0.80 | IoU≥0.90 | IoU≥0.95 | erreur moy. (px) | IoU moy. | temps pipeline (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| contour | 38 | 100 % | 100 % | 100 % | 1.31 | 0.994 | 131 |
| image_border | 12 | 0 % | 0 % | 0 % | 607.57 | 0.066 | 52 |

Figures : `outputs/figures/`. Détail par image : `outputs/evaluation.csv`.
