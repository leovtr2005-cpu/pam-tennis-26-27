"""CORRECTION (une seule fois par match) : recaler les TEMPS des squelettes déjà calculés par le 06.

Le défaut (trouvé le 2 décembre 2026, corrigé dans commun.py, Video.lire) : le 06 lit chaque passage à partir de
début - 0,5 s. Quand ce temps tombe ENTRE deux images (ex. 6973,5 s = image 174337,5), ffmpeg renvoie l'image
suivante EN DOUBLE (174338, 174338, 174339…), alors que Video.lire donnait à la n-ième image le temps t0 + n / FPS.
Résultat dans les .npz du 06 :
  - passages lus à partir d'une DEMI-image : la 1re image est un doublon, et toutes les autres portent un temps
    trop grand d'une image (squelette en RETARD d'une image dans les clips) ;
  - passage lu à partir d'un temps NÉGATIF (le passage qui commence à 0 s, lu à -0,5 s) : ffmpeg part de 0, les temps
    sont trop petits de 0,5 s (squelette en AVANCE de 12 images : frappe_001_02).
Les SQUELETTES sont justes (calculés sur la bonne image) : seuls leurs TEMPS sont faux. On les recale ici, sans
relancer le 06 (des heures). La vidéo n'est pas touchée.

Ce que fait le script, pour le match choisi par PAM_MATCH (comme les autres scripts) :
  1. SAUVEGARDE : copie du dossier 06_squelettes/ en 06_squelettes_avant_recalage/ (s'il n'existe pas déjà) ;
  2. dans chaque .npz, pour chaque passage (suite d'images de même numéro de passage) :
       1er temps t0 (= le début demandé à ffmpeg), f = partie décimale de t0 x FPS
       - t0 < 0                    -> temps + |t0| (ffmpeg est parti de l'image 0)
       - f = 0                     -> rien à faire (départ sur une image exacte)
       - f = 0,5                   -> 1re image (doublon) retirée, temps des autres reculés d'une image
       - autre f                   -> ARRÊT (cas jamais rencontré : ffmpeg ne double que si f <= 0,5, à vérifier)
     puis chaque temps est remis exactement sur sa grille (numéro d'image / FPS) ;
  3. une marque 'temps_recales' est ajoutée dans chaque .npz : relancer le script ne refait rien.
Ensuite, il faut relancer la chaîne à partir du 07 (07 -> barrière -> 09b -> 11…).

Utilisation (depuis scripts_analyse_match, venv activé) :
  PAM_MATCH=ao2025_qf_djokovic_alcaraz python3 controles/recaler_temps_06.py
  PAM_MATCH=ao2025_f_sinner_zverev     python3 controles/recaler_temps_06.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # pour trouver commun.py
from commun import DOSSIER_SQUELETTES, FPS, MATCH, numero_image

fichiers = sorted(DOSSIER_SQUELETTES.glob('*.npz'))
if not fichiers:
    raise SystemExit(f'Aucun .npz dans {DOSSIER_SQUELETTES}')
print(f'{MATCH} : {len(fichiers)} fichiers de squelettes dans {DOSSIER_SQUELETTES}')

# ---- 1) sauvegarde
sauvegarde = DOSSIER_SQUELETTES.parent / f'{DOSSIER_SQUELETTES.name}_avant_recalage'
if sauvegarde.exists():
    print(f'sauvegarde déjà présente : {sauvegarde} (non écrasée)')
else:
    shutil.copytree(DOSSIER_SQUELETTES, sauvegarde)
    print(f'sauvegarde : {sauvegarde} ({len(list(sauvegarde.glob("*.npz")))} fichiers)')

# ---- 2) recalage
bilan = {'deja': 0, 'exact': 0, 'demi': 0, 'negatif': 0}
doublons = []                                   # écart entre squelettes du doublon (images 1 et 2), pour contrôle
for f in fichiers:
    d = dict(np.load(f))
    if 'temps_recales' in d:
        bilan['deja'] += 1
        continue
    t, kp, pas = d['t'], d['kp'], d['passage']
    debuts = [0] + [i for i in range(1, len(pas)) if pas[i] != pas[i - 1]]     # début de chaque passage du fichier
    garder, nouveaux_t = [], []
    for a, b in zip(debuts, debuts[1:] + [len(pas)]):
        t0 = float(t[a])
        x = t0 * FPS
        frac = round(x - np.floor(x), 6) % 1
        if t0 < 0:
            # ffmpeg est parti de l'image 0 (pas de doublon : 0 est une image exacte)
            idx, n = list(range(a, b)), np.arange(b - a)
            bilan['negatif'] += 1
        elif frac == 0:
            idx, n = list(range(a, b)), np.round(x).astype(int) + np.arange(b - a)
            bilan['exact'] += 1
        elif frac == 0.5:
            # images reçues : ceil, ceil (doublon), ceil + 1, … -> on retire la 1re, la k-ième (k >= 1) est ceil + k - 1
            idx, n = list(range(a + 1, b)), int(np.ceil(x)) + np.arange(b - a - 1)
            bilan['demi'] += 1
            if b - a >= 3 and np.isfinite(kp[a:a + 3, :, :, :2]).all():
                doublons.append((np.abs(kp[a, :, :, :2] - kp[a + 1, :, :, :2]).mean(),
                                 np.abs(kp[a + 1, :, :, :2] - kp[a + 2, :, :, :2]).mean()))
        else:
            raise SystemExit(f'ARRÊT : {f.name}, passage {pas[a]} : départ à {t0} s = image {x:.3f}, fraction {frac} '
                             f'jamais rencontrée. Vérifier ce que renvoie ffmpeg dans ce cas avant de recaler.')
        garder += idx
        nouveaux_t.append(n / FPS)
    nouveaux_t = np.concatenate(nouveaux_t)
    # contrôle : un numéro d'image par squelette dans chaque passage, et les numéros se suivent
    for p in np.unique(pas[garder]):
        m = numero_image(nouveaux_t[pas[garder] == p])
        assert (np.diff(m) == 1).all(), f'{f.name}, passage {p} : numéros d image qui ne se suivent pas'
    d['t'], d['kp'], d['passage'] = nouveaux_t, kp[garder], pas[garder]
    d['temps_recales'] = np.array(True)
    np.savez_compressed(f, **d)

print(f"passages : {bilan['exact']} déjà justes (départ sur une image), {bilan['demi']} recalés d'une image "
      f"(doublon retiré), {bilan['negatif']} partis avant 0 s (temps avancés) ; "
      f"{bilan['deja']} fichier(s) déjà recalé(s), non retouché(s)")
if doublons:
    e = np.array(doublons)
    print(f'contrôle du doublon (écart moyen en px entre squelettes) : images 1-2 (même image) {np.median(e[:, 0]):.2f} '
          f'px, images 2-3 (images voisines) {np.median(e[:, 1]):.2f} px (médianes sur {len(e)} passages)')
