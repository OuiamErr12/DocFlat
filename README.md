# DocFlat — correction de perspective de documents

Sujet 11 (Document Perspective Correction). À partir d'une photo de document
prise de biais, DocFlat retrouve les 4 coins de la page puis la redresse pour
obtenir une vue de face, avec en option un rendu noir et blanc façon scanner.

## Structure

| Fichier | Rôle | Personne |
|---|---|---|
| `preprocessing.py` | redimensionnement (ratio conservé), niveaux de gris, flou gaussien | A |
| `detection.py` | Canny, HoughLinesP, plus grand quadrilatère (findContours + approxPolyDP), solutions de secours, visualisations. Fournit `detect_document(image)` → coins (4, 2) float32 | A |
| `transform.py` | `order_points`, `output_size`, matrice de perspective OpenCV et NumPy « à la main », `warpPerspective`, effet scan, coins cliqués à la main | B |
| `main.py` | pipeline complet, une image ou traitement par lot | B |
| `evaluation.py` | jeu synthétique avec vérité terrain, métriques, figures | B |
| `app.py` | interface web Streamlit pour la démo | A + B |

Données :

- `data/test_images/` : 50 scans du dataset Kaggle `scan_doc_rotation`. Ce sont des pages déjà plates, sans perspective.
- `data/demo_perspective/` : 4 démos en perspective générées par A.
- `data/phone/` : photos prises au téléphone pour la démo en direct.
- `data/synthetic/` : jeu d'évaluation régénéré par `evaluation.py` (non versionné).

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Commandes

```powershell
# Auto-test de la phase 3 (order_points, matrices NumPy / OpenCV, warp)
.venv\Scripts\python.exe transform.py

# Une image : résultat + planche avant / après dans outputs/corrected/
.venv\Scripts\python.exe main.py --image photo.jpg --scan --show

# Coins cliqués à la main (clic x4, r = recommencer, Entrée = valider)
.venv\Scripts\python.exe main.py --image photo.jpg --manual

# Traitement par lot
.venv\Scripts\python.exe main.py --batch data/test_images data/demo_perspective --scan
.venv\Scripts\python.exe main.py --batch data/phone --scan

# Évaluation (phase 4)
.venv\Scripts\python.exe evaluation.py --n 50 --seed 0

# Visualisations de la détection (A)
.venv\Scripts\python.exe detection.py --data data --out outputs
```

## Interface de démo

```powershell
.venv\Scripts\streamlit.exe run app.py
```

L'interface s'ouvre sur http://localhost:8501. Elle prend une photo importée,
une photo prise à la webcam ou au téléphone, ou une image d'exemple. Elle
affiche :

- les coins détectés et les étapes de la détection
- le document redressé, et l'effet scan avec les réglages `block_size` et `C`
- les deux matrices de perspective (OpenCV et NumPy) et leur écart
- les temps de détection et de traitement

On peut aussi corriger les coins à la main et télécharger le résultat en
PNG. Un onglet reprend les résultats de l'évaluation. `app.py` ne fait que
réutiliser les fonctions de `detection.py` et `transform.py`.

## Évaluation

Les scans de `data/test_images` sont déjà plats, donc ils ne permettent pas de
mesurer la correction. `evaluation.py` colle chacune des 50 pages en
perspective sur un fond 1200x900 (`detection.make_perspective_demo`) avec des
coins aléatoires dont on connaît les vraies positions. Le tirage est fait
avec une graine fixe et répartit les images sur 4 niveaux :

- **léger** : peu de perspective, rotation de moins de 5°
- **fort** : un côté raccourci de 18 à 32 %
- **rotation** : rotation de 15 à 30°
- **petit** : la page occupe 4 à 9 % de l'image

Une image est réussie si l'IoU entre le quadrilatère détecté et le vrai est d'au moins 0.90.

| indicateur | valeur |
|---|---:|
| réussite IoU ≥ 0.80 / 0.90 / 0.95 | 76 % / **76 %** / 76 % |
| erreur médiane des coins | 1.36 px |
| erreur moyenne des coins (tirée vers le haut par les échecs) | 146.82 px |
| IoU moyenne | 0.771 |
| temps moyen `detect_document` / pipeline complet | ~106 ms / ~112 ms |
| écart max matrice NumPy / OpenCV | 3.6e-05 (3.2e-05 px sur les coins) |

| niveau | n | réussite IoU ≥ 0.90 | erreur moy. (px) | IoU moy. |
|---|---:|---:|---:|---:|
| léger | 13 | 100 % | 1.20 | 0.995 |
| fort | 13 | 100 % | 1.27 | 0.994 |
| rotation | 12 | 100 % | 1.48 | 0.994 |
| petit | 12 | 0 % | 607.57 | 0.066 |

Les temps varient d'environ ±20 % d'une exécution à l'autre. Le détail est
dans `outputs/evaluation_summary.md` et `outputs/evaluation.csv`, les figures
dans `outputs/figures/` (histogramme des erreurs, IoU par niveau, meilleurs et
pires cas).

## Limites

- **Petits documents.** La détection rejette tout quadrilatère de moins de
  10 % de l'aire de l'image (`MIN_AREA_RATIO`). Elle se replie alors sur les
  bords de l'image, ce qui revient à ne pas corriger du tout. Ce cas explique
  tous les échecs de l'évaluation. `main.py` affiche un avertissement et
  propose `--manual`.
- **Le repli `image_border` est silencieux.** Le contrat ne fait pas la
  différence entre « document plein cadre » et « rien trouvé ». Seule la clé
  `method` de `detect_document_debug` permet de les distinguer.
- **Jeu synthétique.** Le fond est uniforme et sombre, la page blanche, sans
  ombre ni pliure ni flou de bougé. Les vraies photos de `data/phone/` restent
  le test décisif.
- **Proportions.** La taille de sortie est estimée à partir des côtés du
  quadrilatère. Une forte perspective déforme un peu le ratio réel de la page,
  qui n'est pas connu.
- **Effet scan.** Un liseré de fond d'1 à 2 px peut subsister sur les bords
  après le seuillage adaptatif.
