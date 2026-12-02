# Archives du match Djokovic–Alcaraz

Rangement du 2 décembre 2026. Ces éléments ne sont plus lus ni écrits par aucun script, aucune chaîne (`.sh`) ni aucun
contrôle : la vérification a été faite par grep dans tous les `.py`, les `.sh`, le README et le LISEZMOI. Ils ont été
**déplacés** avec `mv`, pas supprimés. Les 17 empreintes du match sont restées identiques après le déplacement.
Les journaux (`log_*.txt`) anciens sont dans `../_logs/` ; `log_chaine_match_complet.txt` reste à sa place, parce que
`controles/chaine_match_complet.sh` y écrit.

| Élément | Ce que c'était | Pourquoi il est archivé |
|---|---|---|
| `07_frappes_avant_ordre.csv` | Le `07_frappes.csv` d'avant la correction de l'ordre des coups (24 novembre) | Remplacé par `07_frappes.csv` ; gardé pour la comparaison avant / après |
| `09b_medias_perimes/` | Médias du 09b (clips, images) devenus faux après la correction de l'ordre des coups | Le 09b les a refaits ; plus utilisés |
| `09b_medias_perimes_recuperation/` | Dossier prévu pour les médias périmés de la récupération de coups | Vide ; gardé pour la trace |
| `avant_recuperation/` | Copies du 04, du 07, des annotations et du rapport du 11 avant la récupération de coups (26 novembre) | Sauvegarde ponctuelle, remplacée par les fichiers actuels |
| `09b_medias_hors_dataset/` | Médias des frappes sorties du dataset (points écartés 24, 67, 79, 156, 218, 223, 240…) | Ces frappes ne sont plus dans le dataset |
| `12_comparaison_point_018.png` | Graphique de l'ANCIEN prototype du 12 (frappes sans MCP du point 18 comparées au 07) | Le nouveau 12 ne fait plus de graphique ; la comparaison est faite par le 14 dans `../sans_mcp/` |
| `12_frappes_auto.csv` | Sortie de l'ANCIEN prototype du 12, sur le seul point 18 | Remplacé par `../sans_mcp/12_frappes_auto.csv` (tous les passages) |
| `empreintes_avant_multimatch.txt` | Empreintes de référence avant le passage au multi-match (phase 1) | Référence dépassée ; référence actuelle : `../empreintes_apres_exclusion_11.txt` |
| `empreintes_apres_retours_encadrant.txt` | Empreintes de référence après les retours de l'encadrant (1er décembre) | Référence dépassée (même remplaçante) |
| `planches_aveugle/` | 3 planches du point 185 (frappes 04, 09, 21) : contrôle À L'AVEUGLE du recalage de l'impact sur le son (20 novembre) | Contrôle terminé (0 image d'écart sur ces 3 frappes) ; aucun script ne les utilise |

Restent à leur place, parce qu'ils sont encore référencés par le code (à traiter lors du grand rangement après la
phase 2, en corrigeant les chemins) : `04_videos_brutes/`, `06_squelettes_avant_b/`, `08_videos_points/`, `09_dataset/`,
`10_extraits.csv`.
