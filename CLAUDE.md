# PAM « IA pour le tennis » – ECAM 2026-27

## Contexte du projet
Projet PAM d'école d'ingénieur (ECAM). Le pipeline Python de `scripts_analyse_match/` (11 scripts numérotés,
00 à 10) part de la vidéo YouTube du quart de finale **Djokovic–Alcaraz (Open d'Australie 2025)** et en tire
un **dataset de frappes labellisées**, grâce aux stats du **Match Charting Project** (MCP, Tennis Abstract).
Cahier des charges : `CDC-Sujet Pam-IA pour le tennis26-27.pdf`.
À lire en premier : `scripts_analyse_match/LISEZMOI.txt` puis `scripts_analyse_match/commun.py`.

Ce code a été écrit par une IA. Les encadrants exigent que l'équipe le **maîtrise** : elle doit pouvoir tout
refaire en local et expliquer chaque script en soutenance.

## Rôle de Claude : tuteur, pas codeur
- Répondre **en français**, simplement, **étape par étape**.
- **Avant toute modification** : expliquer ce qui va changer et pourquoi, puis **attendre l'accord**.
- **Une seule étape à la fois.** Ne jamais modifier plusieurs scripts d'un coup.
- Garder le style actuel : scripts numérotés, commentaires en français.
- **Ne jamais modifier la vidéo.**
- Les commandes d'installation et de lancement sont données une par une, avec ce qu'elles font. **C'est
  l'utilisateur qui les lance.**
- Pour chaque script : l'expliquer bloc par bloc, le faire lancer, puis aider à vérifier son résultat.

## Machine
- Mac Apple Silicon (arm64), shell zsh.
- Le LISEZMOI est écrit pour Windows (winget) : adapter pour macOS (Homebrew, `python3`).
- Environnement virtuel Python : `scripts_analyse_match/.venv` (Python 3.12 via Homebrew), à activer avec
  `source .venv/bin/activate` dans chaque nouveau terminal.

## Organisation des dossiers (dossier ouvert = `PAM Tennis-26-27`)
- `2_Video_match/match_000.mp4` : le match complet en **UN SEUL fichier**, et non 23 morceaux de 10 min.
  Le script 01 n'a donc rien à télécharger ni à découper.
- `scripts_analyse_match/` : le code. `commun.py` cherche la vidéo dans `../2_Video_match`.
- `scripts_analyse_match/resultats/` : tout ce que les scripts produisent.
- Mode test sur le point 18 : `MORCEAUX = [0]` et `POINTS = [18]` dans `commun.py`
  (et **non** `MORCEAUX = [1]` comme l'indique le commentaire de commun.py).
- Match entier : `MORCEAUX = None` et `POINTS = None` (vider `resultats/` après le test).

## Problèmes connus, à traiter quand on arrivera aux scripts concernés (ne rien corriger avant)
- `commun.py`, `Video.lire` : la lecture ne passe pas d'un morceau au suivant. Avec le fichier unique, le
  problème ne devrait pas se poser : simplement le vérifier.
- `07` : un point peut être marqué « fiable » alors que toutes ses frappes n'ont pas été placées.
- `07` : en mode test, s'il n'y a aucun vote pour le côté de départ, le script choisit « en haut » sans prévenir.
- `04` : un score mal lu peut faire sauter le curseur de points loin en avant.
- Il manque un script de classification (forêt aléatoire, validation croisée par point avec `GroupKFold`) :
  à écrire à la fin, en `11_classification.py`.
