# PAM « IA pour le tennis » – ECAM 2026-27

## Le but du projet
On part de la vidéo du quart de finale **Djokovic–Alcaraz (Open d'Australie 2025)** et des statistiques du
**Match Charting Project** (MCP, Tennis Abstract). Avec elles, on construit un **dataset de frappes labellisées** :
pour chaque frappe, l'instant, le joueur, le type de coup, le squelette et un clip vidéo.
Ensuite, une **forêt aléatoire** apprend à reconnaître le type de coup à partir du squelette seul.

Pour aller plus loin, lire `scripts_analyse_match/LISEZMOI.txt` puis `scripts_analyse_match/commun.py`.
Le sujet est dans `CDC-Sujet Pam-IA pour le tennis26-27.pdf`.

## Le pipeline
Les scripts se lancent dans l'ordre, depuis `scripts_analyse_match/`. Chacun lit les résultats des précédents
et écrit les siens dans `scripts_analyse_match/resultats/<match>/` : un dossier par match (pour ce match :
`resultats/ao2025_qf_djokovic_alcaraz/`). Le match est réglé dans `commun.py` (`MATCHS`) et choisi par la variable
d'environnement `PAM_MATCH` (par défaut : ce match).

| Script | Rôle | Entrée | Sortie (dans `resultats/<match>/`) |
|---|---|---|---|
| `00_verifier_installation.py` | Vérifier que Python, les bibliothèques, ffmpeg et Tesseract sont installés | – | message à l'écran |
| `01_telecharger_video.py` | Télécharger la vidéo YouTube (inutile si la vidéo est déjà placée, voir plus bas) | lien YouTube | `../2_Video_match/match_000.mp4` |
| `02_stats_mcp.py` | Télécharger et décoder les stats MCP, point par point et coup par coup | site Tennis Abstract | `02_points_mcp.json` (261 points) |
| `03_decouper_passages_de_jeu.py` | Repérer les « passages de jeu » filmés par la caméra principale | vidéo | `03_passages.json` |
| `04_relier_passages_aux_points.py` | Lire le score affiché (OCR) et relier chaque passage à un point du MCP | vidéo, 02, 03 | `04_passages_points.json`, `04_videos_brutes/` |
| `05_calibrer_court.py` | Calculer l'homographie pixels → mètres à partir des lignes du court | vidéo | `05_homographie.json`, `05_controle_calibration.jpg` |
| `06_squelettes.py` | Squelettes des deux joueurs (YOLO11, 17 articulations), image par image | vidéo, 04, 05 | `06_squelettes/point_XXX.npz` |
| `07_detecter_frappes.py` | Placer chaque coup du MCP dans le temps (vitesse du poignet, puis recalage sur le son de l'impact) | vidéo, 02, 04, 05, 06 | `07_frappes.csv` |
| `08_video_squelettes.py` | Une vidéo par point, avec le squelette du frappeur | vidéo, 06, 07 | `08_videos_points/` |
| `09_dataset.py` | Première version, simple, du dataset | vidéo, 02, 06, 07 | `09_dataset/` |
| `09b_dataset_complet.py` | **Le dataset complet** : annotations, détails techniques, squelettes, 6 médias par frappe, dictionnaire des données | vidéo, 02, 04, 05, 06, 07 | `09b_dataset_complet/` |
| `09c_planches_impact.py` | Planches d'images pour mesurer à la main l'erreur sur l'instant d'impact | 09b, 07 | `planches_impact/` (dont `impact_reel.csv`) |
| `10_video_resumee.py` | Le match réduit aux seuls moments des frappes | vidéo, 07, 08 | `10_match_resume.mp4`, `10_match_squelettes.mp4` |
| `11_classification.py` | Reconnaître le type de coup à partir du squelette (forêt aléatoire, validation par point) ; sauvegarder le modèle final | 09b | `11_classification/` (rapport, matrice de confusion, prédictions, `modele_coups.joblib` + `.json`) |
| `12_frappes_sans_mcp.py` | Mode **sans MCP** : trouver les frappes passage par passage (côté du frappeur, service), seuils réglés sur le point 18 puis figés | 03, 05, 06, vidéo (son) | `sans_mcp/12_frappes_auto.csv`, `12_bilan.json` |
| `13_appliquer_modele.py` | Mode sans MCP : donner un type de coup à chaque frappe du 12, avec le modèle du 11 (sans réapprendre) | 06, 12, modèle du 11 | `sans_mcp/13_coups_auto.csv` |
| `14_comparer_sans_mcp.py` | Mesurer le mode sans MCP : comparaison au MCP (et au dataset s'il existe) | 02, 04, 13 (+ 07, 09b) | `sans_mcp/14_comparaison.txt` |
| `controles/controle_suivi.py` | Vérifier que le 06 suit bien les joueurs, et pas l'arbitre de chaise | 04, 05, 06 | tableau à l'écran, `controle_suivi_06.jpg` |
| `controles/empreintes.py` | Vérifier que rien n'a bougé : empreintes des 17 résultats clés d'un match ; `--ecrire FICHIER` écrit une nouvelle référence, `--comparer FICHIER` compare (code 1 si une ligne diffère). Référence actuelle du match 1 : `empreintes_apres_exclusion_52.txt` | 02 à 11, 09c | empreintes à l'écran ou fichier de référence |
| `controles/recaler_temps_06.py` | Correction faite une fois par match (2 décembre 2026) : recaler les temps des squelettes déjà calculés par le 06 (doublon de ffmpeg), avec une sauvegarde, sans relancer le 06 | 06 | `06_squelettes/` recalé, `06_squelettes_avant_recalage/` |
| `controles/verif_recalage.py` | Vérifier que les squelettes sont sur la bonne image : YOLO relancé sur des clips tirés au hasard, décalage attendu = 0 | 06, 09b (match 1) ou 12 (match 2) | décalage par clip à l'écran, fichier json |
| `controles/sans_fuite_sans_mcp.py` | Mesurer le mode sans MCP sur le match 1 sans fuite d'information (type prédit par le pli du 11 qui n'a pas vu le point, pénalité choisie sur une moitié des points) | 11, 12, 13, 14 | `sans_mcp/sans_fuite.json` |
| `controles/chaine_match_complet.sh` | Enchaîner, sur tout le match : fin du 06 → contrôle du suivi (barrière) → 07 → 09b → 09c | – | `log_chaine_match_complet.txt` |

`commun.py` regroupe les réglages partagés par tous les scripts : points à traiter, main de chaque joueur,
lecture de la vidéo, etc. `modele_coups.py` regroupe ce que le 11 et le 13 doivent faire à l'identique
(fenêtre de 26 images, normalisation des squelettes, sauvegarde du modèle).

## Installer et lancer (macOS)
Ces commandes sont écrites pour un Mac avec Homebrew. Le LISEZMOI est écrit pour Windows (winget).

1. **Les outils système**
   ```
   brew install python@3.12 ffmpeg tesseract
   ```
2. **L'environnement Python.** Placez-vous dans `scripts_analyse_match/`, puis :
   ```
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   La commande `source .venv/bin/activate` est à relancer dans chaque nouveau terminal.
3. **La vidéo**
   - Placez le match complet, en **un seul fichier**, sous `2_Video_match/match_000.mp4`, à la racine du projet.
   - `commun.py` va la chercher dans `../2_Video_match`.
4. **Vérifier l'installation**
   ```
   python3 00_verifier_installation.py
   ```
5. **Faire un test rapide sur le point 18.** Dans `commun.py`, mettez `MORCEAUX = [0]` et `POINTS = [18]`.
   Lancez ensuite les scripts un par un, par exemple :
   ```
   python3 02_stats_mcp.py
   ```
   et ainsi de suite jusqu'au 09b.
6. **Traiter le match entier.**
   - Remettez `POINTS = None` dans `commun.py` et videz `resultats/<match>/`.
   - Le 06 dure plusieurs heures. Branchez le Mac sur un chargeur puissant et empêchez la mise en veille :
     ```
     caffeinate -is python3 -u 06_squelettes.py
     ```

## Résultats clés (match entier)
| Mesure | Résultat |
|---|---|
| Frappes dans le dataset | **1 181**, sur 223 points, soit 82,0 % des 1 441 coups du MCP ; 242 marquées `a_verifier` (raison dans `raison_a_verifier`), dont 160 pour un écart anormal avec un coup voisin |
| Précision de l'instant d'impact, mesurée à la main sur les points 18 et 185 | **34/47** frappes à ±1 image (0,04 s), contre 16/47 avant le recalage sur le son |
| Contrôle visuel des étiquettes (30 frappes tirées au hasard, graine 2026) | **30/30** joueurs justes, **30/30** types de coup justes (une de ces frappes, 156_10, n'est plus dans le dataset : son point a été écarté) |
| Classification du type de coup (4 classes, fenêtre de 26 images, version B) | **92,2 % ± 0,3** d'exactitude (base naïve (toujours Coup droit) : 34,4 %, soit 374/1088), **84,6 % ± 0,6** en exactitude équilibrée (balanced accuracy) (base naïve : 25,0 %) ; rappel par classe : service 99,3 %, coup droit 93,3 %, revers 94,8 %, slice 51,1 % ± 2,4 |
| Classification sur le squelette à l'impact seul (version A) | **87,5 % ± 0,4** d'exactitude, **77,6 % ± 0,5** en exactitude équilibrée ; slices reconnus : 33,1 % ± 2,1 |
| Classification apprise sur un joueur, testée sur l'autre (version B) | Djokovic → Alcaraz : **88,0 % ± 0,4** (équilibrée 78,0 % ± 0,7) ; Alcaraz → Djokovic : **91,9 % ± 0,4** (équilibrée 84,6 % ± 1,2) |

Tableau complet (pour le rapport), avec la matrice de confusion moyenne et les valeurs d'avant les corrections du
2 décembre : `scripts_analyse_match/resultats/ao2025_qf_djokovic_alcaraz/tableau_final.txt`.

Les scores de classification sont des **moyennes ± écarts-types sur 10 découpages** de la validation croisée (graines
0 à 9 pour le découpage par point et pour la forêt aléatoire) : un seul découpage peut s'écarter de plusieurs points,
surtout pour les slices (80 frappes seulement). Ils sont calculés par `controles/stabilite_11.py` (lancé par la
chaîne après le 11), qui réutilise les fonctions du 11 :
`scripts_analyse_match/resultats/ao2025_qf_djokovic_alcaraz/11_classification/stabilite.txt`. Le rapport détaillé du
11 (`rapport.txt`, même dossier) est fait avec un seul découpage (graine 0).

Les **52 frappes à défaut visible** sont **exclues de l'apprentissage et de l'évaluation** (43 dans les 4 classes) :
squelette sur une autre personne (18), changement de plan dans la fenêtre du clip (15), 10 images ou plus sans
squelette (10), gros plan (8), image de l'impact sur un autre plan (6), squelette incomplet à l'impact (6) ; une
frappe peut avoir plusieurs raisons. Elles restent dans le dataset, signalées. Sans cette exclusion, la version B fait
91,9 % ± 0,2 (équilibrée 84,4 % ± 0,4) : l'exclusion change très peu le score.

**Défaut corrigé le 2 décembre 2026 : squelettes décalés d'une image.** ffmpeg, à qui l'on demande de partir entre
deux images, renvoie l'image suivante en double ; `Video.lire` numérotait donc tout le passage une image trop loin.
Les squelettes avaient une image de retard sur 146 passages sur 289 du match 1 (95 sur 170 du match 2), et 12 images
d'avance sur le 1er passage du match. Correction : `Video.lire` part toujours d'une image exacte, et les squelettes
déjà calculés ont été recalés (`controles/recaler_temps_06.py`) puis vérifiés sur des clips tirés au hasard
(`controles/verif_recalage.py` : décalage 0 sur 30/30 et 10/10). Effet : impact 34/47 inchangé, classification B
inchangée (dans les écarts-types), version A −1,4 point.

## Mode sans MCP
Le but final : retrouver les coups d'un match **sans** les stats du MCP. Trois scripts :
- **12** trouve les frappes passage par passage (pic de vitesse du poignet, son de l'impact, service = bras levé,
  programmation dynamique qui fait alterner les joueurs). Il donne le côté du frappeur (bas / haut), pas son nom ;
- **13** donne à chaque frappe un type de coup, avec le modèle appris par le 11 sur Djokovic–Alcaraz, **sans le
  réapprendre** ;
- **14** compare le résultat au MCP. C'est le seul de ces trois scripts qui lit le MCP : il sert de corrigé.

**Règle de réglage.** Les seuils du 12 ont été réglés sur le point 18, puis la pénalité par frappe
(`PENALITE_FRAPPE`) sur le match 1 entier. Ils sont maintenant **figés**. Le match 2 (Sinner–Zverev, finale de
l'Open d'Australie 2025) n'a servi qu'à **une seule mesure**, sans aucun réglage dessus.

| Indicateur | Match 1 : 223 points du dataset, SANS FUITE | Match 2 : 138 points retrouvés |
|---|---|---|
| Coups au MCP / coups trouvés | 1 183 / 1 448 | 906 / 1 064 |
| Frappes retrouvées (même côté, ±0,12 s) | 74,9 % | — (pas de référence datée) |
| Fausses frappes | 38,8 % | — |
| Points au bon nombre de coups | 32,7 % | **21,0 %** |
| … et bon joueur à chaque coup | 31,4 % | **18,1 %** |
| Type juste, parmi les frappes retrouvées / les coups alignés (4 classes) | 93,9 % ± 0,4 | **80,2 %** |
| Type juste, rapporté à tous les coups du MCP (4 classes) | 71,6 % ± 0,3 | **72,1 %** |

**Match 1 sans fuite** (`controles/sans_fuite_sans_mcp.py`) : chaque frappe trouvée reçoit son type du modèle du pli
du 11 qui n'a pas vu son point (10 graines), et la pénalité du 12 est choisie sur une moitié des points puis mesurée
sur l'autre (1,25 et 1,0). Sans ces précautions, le type paraissait juste à 97 à 98 % parmi les frappes retrouvées :
c'était une fuite. Le match 2 n'a jamais servi au réglage ni à l'apprentissage.

Pour lire ce tableau :
- **Bon joueur** : sans MCP, on connaît le côté, pas le nom. Pour comparer, le côté de départ est déduit par un vote
  des services, puis on suit les changements de côté du MCP.
- **Ce qui limite surtout le mode sans MCP**, ce sont les **fausses frappes**, et non le type de coup : il y a des
  gestes avant le premier coup ou après le dernier, et des pics de vitesse au milieu de l'échange sans frappe.
  C'est pour ça que le nombre de coups n'est juste que sur 21 à 33 % des points.
- **Sur le match 2**, une partie des points manque aussi parce que la caméra principale change de cadrage (voir
  « Limites connues »).

Détails : `scripts_analyse_match/resultats/<match>/sans_mcp/14_comparaison.txt`.

## Limites connues
- **Instants d'impact décalés.** Le 07 place l'impact sur le « pop » de la raquette le plus proche du pic de
  vitesse du poignet ; il se trompe parfois de pop (rebond, bruit). Sur les points 18 et 185, mesurés image par
  image, 34 frappes sur 47 sont à ±1 image. Mais sur un échantillon de 20 frappes signalées « écart anormal »
  (graine 2026), 6 des 16 mesurables (≈ 40 %) sont décalées de plus de 2 images : sur les 156 frappes « écart
  anormal », cela ferait **entre 25 et 95 frappes** décalées. Elles restent en `a_verifier`. Prendre le pic de
  vitesse du poignet à la place ne corrige que 2 des 6 cas : ce n'est donc pas une correction automatique fiable.
  Le point 223, décalé dans les deux sens, a été écarté.
  Après le recalage des squelettes, 255 impacts ont bougé (185 d'une image, comme attendu, et 70 de 2 images ou
  plus). Sur 20 de ces 70 tirés au hasard (graine 2026), 17 mesurables : 9 mieux placés, 7 moins bien, 1 équivalent ;
  à ±1 image, 7/17 avant contre 3/17 après. Quand le nouvel impact se trompe, il est souvent 3 à 6 images trop tôt :
  le choix du pic par le 07 est à revoir (`controle_impacts_deplaces/`). Le point 108 a vu tout son placement
  décalé de deux coups ; il reste à vérifier sur le point entier.
- **Squelette et plan caméra.** Le squelette peut sauter sur une autre personne (arbitre de chaise), manquer à
  l'impact, ou manquer au début d'un 1er service (le plan large n'arrive qu'au dernier moment) ; la fenêtre de
  26 images peut aussi passer sur un autre plan (gros plan, logo). Ces frappes sont en `a_verifier`. Si l'image de
  l'impact elle-même n'est pas filmée par la caméra principale (9 frappes), leurs positions en mètres sont vides.
  Le clip zoom a un cadre mobile qui suit le joueur ; il reste mauvais quand la fenêtre change de plan.
- **Cadrages multiples (découvert sur le 2e match, Sinner–Zverev).** Le pipeline suppose une caméra principale
  au cadrage FIXE : une seule image de référence (03) et une seule calibration (05). Sur la finale Sinner–Zverev,
  la caméra principale change de cadrage d'un point à l'autre : le 03 rate ces échanges (30 points sur 190) et une
  calibration unique se tromperait de 1 à 3 m sur eux. Il faudra un 03 à plusieurs cadrages et une calibration par
  cadrage. Le match 1 n'est presque pas touché (2 points manquants sur 12 pourraient s'expliquer ainsi).

## Ce qui n'est pas dans ce dépôt
Ces fichiers sont trop lourds pour git et sont exclus par `.gitignore` :

| Élément | Taille | Où le trouver |
|---|---|---|
| La vidéo du match (`2_Video_match/`) | ≈ 3,3 Go | Sur YouTube : https://www.youtube.com/watch?v=ATI9B7ZLof8 (lien aussi dans `Match Alcaraz-Djokovic.url`). On peut la télécharger avec `yt-dlp`, ou avec le script 01. |
| Le dataset et tous les résultats (`resultats/<match>/`), dont `09b_dataset_complet/` | ≈ 1,3 Go pour le dataset | À regénérer en lançant le pipeline, ou à demander à l'équipe. Seuls quelques résultats sont suivis dans git : `impact_reel.csv`, le contrôle des étiquettes, les résultats du 11 et `tableau_final.txt`. |
| Les poids YOLO (`yolo11n.pt`, `yolo11s-pose.pt`) | ≈ 25 Mo (5 + 19 Mo) | Téléchargés **automatiquement** par la bibliothèque `ultralytics` au premier lancement du 06. |
| L'environnement Python (`.venv/`) | ≈ 1,3 Go | À recréer avec l'étape 2 ci-dessus. |

Les stats MCP ne sont pas stockées non plus : le script 02 les télécharge depuis
[Tennis Abstract](https://www.tennisabstract.com/charting/20250121-M-Australian_Open-QF-Novak_Djokovic-Carlos_Alcaraz.html).
