"""CONTRÔLE du suivi des joueurs (script 06) : suit-il bien Djokovic et Alcaraz, et pas l'arbitre de chaise,
un juge ou un ramasseur ?

Deux vérifications :
  1. un tableau, point par point : part des images où les pieds du joueur suivi tombent « au bord du court »
     (dans la longueur du court, mais à plus d'1 m à l'extérieur des couloirs : là où sont l'arbitre de chaise,
     les juges et les ramasseurs assis ; un joueur n'y est presque jamais). On attend ~0 % pour le joueur du FOND.
     Pour le joueur du bas, une valeur non nulle est normale (joueur parti chercher une balle large, ex. point 97) :
     le 06 ne refuse le bord du court que pour le joueur du fond ;
     Si les anciens squelettes ont été mis de côté dans resultats/<match>/06_squelettes_avant_b/, le tableau montre
     aussi la valeur AVANT la correction du 06 ;
  2. une planche à regarder de ses yeux : pour chaque point (16 au plus), une image au milieu de son plus long
     passage, avec le cadre des deux joueurs suivis (vert = joueur du bas, orange = joueur du haut).

Utilisation (depuis le dossier scripts_analyse_match, venv activé) :
  python3 controles/controle_suivi.py              -> tous les points qui ont des squelettes
  python3 controles/controle_suivi.py 97 121 175   -> seulement ces points
Pour la planche, sans liste de points : ceux mis de côté dans 06_squelettes_avant_b/ s'il y en a, sinon les
points qui ont encore des images « au bord du court » (les plus touchés d'abord).

  python3 controles/controle_suivi.py --barriere   -> tableau + VERDICT, sans planche (pour la chaîne du match
     complet) : code de sortie 1 (ARRÊT) si un joueur du fond est « au bord du court » plus de 5 % du temps ou si
     un point retrouvé dans la vidéo n'a pas de squelettes ; squelette trouvé < 70 % : simple avertissement.

  python3 controles/controle_suivi.py --ordre      -> BARRIÈRE « ordre des coups », APRÈS le 07 (lit 07_frappes.csv) :
     code de sortie 1 (ARRÊT) si un point gardé (« oui » ou « oui sauf N frappes ») a un coup placé avant le
     précédent, ou moins de 0,3 s après un service (le point entier serait décalé, ex. ancien point 4).

Résultat : tableau à l'écran + resultats/<match>/controle_suivi_06.jpg
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # pour trouver commun.py
from commun import (a_des_squelettes, points_a_traiter, RESULTATS, RESULTATS_COMMUN, squelettes_du_point,
                    vers_metres, Video)

H = np.array(json.load(open(RESULTATS_COMMUN / '05_homographie.json'))['H_pixel_vers_metres'])
passages = json.load(open(RESULTATS / '04_passages_points.json'))
AVANT = RESULTATS_COMMUN / '06_squelettes_avant_b'
MAX_PLANCHE = 16
SEUIL_BORD = 0.05                # --barriere : joueur du fond « au bord du court » plus de 5 % du temps -> ARRÊT
SEUIL_VUS = 0.70                 # --barriere : squelette trouvé moins de 70 % du temps -> simple avertissement
ECART_MIN_RETOUR = 0.3           # --ordre : écart minimal entre un service et le coup suivant (même valeur que le 07)

# --ordre : barrière « ordre des coups », à lancer APRÈS le 07 (code de sortie 1 = ARRÊTER la chaîne)
if '--ordre' in sys.argv:
    par_point = {}
    for r in csv.DictReader(open(RESULTATS / '07_frappes.csv', encoding='utf-8-sig'), delimiter=';'):
        par_point.setdefault(int(r['point']), []).append(r)
    gardes = {n: L for n, L in par_point.items() if L[0]['point_fiable'].startswith('oui')}   # oui, oui sauf N
    fautifs = []
    for n, L in sorted(gardes.items()):
        L.sort(key=lambda r: int(r['rang']))
        for a, b in zip(L, L[1:]):
            ecart = float(b['t_impact_s']) - float(a['t_impact_s'])
            if ecart < (ECART_MIN_RETOUR if a['type'] == 'Service' else 0.0):
                fautifs.append(f"{n} (coup {a['rang']} -> {b['rang']} : {ecart:+.2f} s)")
    print(f'BARRIÈRE ORDRE DES COUPS : {len(gardes)} points gardés par le 07')
    print('  ARRÊT si non vide : points gardés avec des coups dans le désordre : '
          + (', '.join(fautifs) if fautifs else 'aucun'))
    sys.exit(1 if fautifs else 0)


def bord_du_court(kp):
    """Part des images où les pieds du joueur (kp : images x 17 x 3) sont « au bord du court »."""
    ok = (kp[:, [15, 16], 2] > 0.2).all(1)
    if not ok.any():
        return 0.0
    x, y = vers_metres(H, kp[ok][:, [15, 16], :2].mean(1)).T
    return float(np.mean((y > 0) & (y < 23.77) & ((x < -1.0) | (x > 11.97))))


def charger(dossier, n):
    """Anciens squelettes mis de côté (06_squelettes_avant_b/, rangés par point), ou None."""
    f = dossier / f'point_{n:03d}.npz'
    return np.load(f) if f.exists() else None


# 1) le tableau
BARRIERE = '--barriere' in sys.argv
demandes = [int(a) for a in sys.argv[1:] if a != '--barriere']
tous = [n for n in points_a_traiter(passages) if a_des_squelettes(n, passages)]
points = [n for n in tous if not demandes or n in demandes]
vus_min = {}
print('point : % des images « au bord du court », joueur du bas / du haut (avant -> après correction si connu)'
      ' · % d images avec squelette')
bilan = {}
for n in points:
    d = dict(zip(('t', 'kp'), squelettes_du_point(n, passages)))
    apres = [bord_du_court(d['kp'][:, c]) for c in (0, 1)]
    vus = [np.isfinite(d['kp'][:, c, 0, 0]).mean() for c in (0, 1)]
    a = charger(AVANT, n)
    avant = [bord_du_court(a['kp'][:, c]) for c in (0, 1)] if a is not None else None
    bilan[n] = apres[1]          # alerte sur le joueur du FOND seulement (en bas, c'est un joueur parti large)
    vus_min[n] = min(vus)
    txt = ' · '.join(f"{nom} {'' if avant is None else f'{avant[c]:4.0%} -> '}{apres[c]:4.0%}"
                     for c, nom in ((0, 'bas'), (1, 'haut')))
    print(f'  {n:3d} : {txt} · squelette trouvé bas {vus[0]:.0%} / haut {vus[1]:.0%}')
encore = [n for n, v in bilan.items() if v > 0]
print(f'points où le joueur du FOND suivi est encore « au bord du court » : {encore if encore else "aucun"}')
print('  (pour le joueur du bas, une valeur non nulle est normale : c\'est le joueur parti chercher une balle large ;'
      ' le 06 ne refuse le bord du court que pour le joueur du fond)')

# --barriere : verdict pour la chaîne du match complet (code de sortie 1 = ARRÊTER la chaîne)
if BARRIERE:
    attendus = points_a_traiter(passages)
    sans = [n for n in attendus if n not in tous]
    au_bord = [n for n in points if bilan[n] > SEUIL_BORD]
    peu_vus = [n for n in points if vus_min[n] < SEUIL_VUS]
    print(f'\nBARRIÈRE : {len(tous)} points avec squelettes sur {len(attendus)} retrouvés dans la vidéo')
    print(f'  AVERTISSEMENT (la chaîne continue) : squelette d un joueur trouvé < {SEUIL_VUS:.0%} du temps : '
          + (', '.join(f'{n} ({vus_min[n]:.0%})' for n in peu_vus) if peu_vus else 'aucun point'))
    print(f'  ARRÊT si non vide : joueur du fond « au bord du court » > {SEUIL_BORD:.0%} : '
          + (', '.join(f'{n} ({bilan[n]:.0%})' for n in au_bord) if au_bord else 'aucun point'))
    print(f'  ARRÊT si non vide : points sans squelettes : {sans if sans else "aucun"}')
    sys.exit(1 if au_bord or sans else 0)

# 2) la planche
if demandes:
    a_montrer = points
elif AVANT.exists() and any(AVANT.glob('point_*.npz')):
    a_montrer = sorted(int(f.stem[-3:]) for f in AVANT.glob('point_*.npz'))
else:
    a_montrer = sorted(encore, key=lambda n: -bilan[n])
a_montrer = a_montrer[:MAX_PLANCHE]
if not a_montrer:
    print('rien à montrer sur la planche')
    sys.exit()
video = Video()
cases = []
for n in a_montrer:
    T, KP, _ = squelettes_du_point(n, passages)
    p = max([p for p in passages if p['point'] == n], key=lambda p: p['fin'] - p['debut'])
    j = int(np.argmin(np.abs(T - (p['debut'] + p['fin']) / 2)))         # image au milieu du plus long passage
    im = video.image(float(T[j]))
    for c, coul, lab in ((0, (0, 220, 0), 'bas'), (1, (0, 140, 255), 'haut')):
        k = KP[j, c]
        v = k[k[:, 2] > 0.3]
        if len(v) >= 5:
            x0, y0 = v[:, :2].min(0) - 12
            x1, y1 = v[:, :2].max(0) + 12
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), coul, 4)
            cv2.putText(im, lab, (int(x0), int(y0) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.2, coul, 3)
    im = cv2.resize(im, (640, 360))
    cv2.rectangle(im, (0, 0), (150, 34), (0, 0, 0), -1)
    cv2.putText(im, f'point {n}', (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cases.append(im)
cases += [np.zeros_like(cases[0])] * (-len(cases) % 4)
planche = np.vstack([np.hstack(cases[i:i + 4]) for i in range(0, len(cases), 4)])
cv2.imwrite(str(RESULTATS / 'controle_suivi_06.jpg'), planche, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f'planche ({len(a_montrer)} points) -> {RESULTATS / "controle_suivi_06.jpg"}')
