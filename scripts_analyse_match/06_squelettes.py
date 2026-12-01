"""ÉTAPE 6 – Squelette des deux joueurs, image par image, sur les passages de chaque point (YOLO).

Un squelette = 17 articulations (format COCO), chacune avec x, y en pixels et une confiance de 0 à 1 :
  0 nez · 1-4 yeux, oreilles · 5-6 épaules · 7-8 coudes · 9-10 poignets · 11-12 hanches · 13-14 genoux · 15-16 chevilles

Deux réseaux de neurones YOLO11 déjà entraînés (téléchargés automatiquement au 1er lancement) :
  - yolo11n.pt      détecte les PERSONNES (un rectangle par personne)
  - yolo11s-pose.pt estime le SQUELETTE dans un rectangle
Pour chaque image :
  1. Détection des personnes une image sur 3 (entre-temps on suit chaque joueur grâce à son squelette).
  2. Quel rectangle est quel joueur : grâce à la calibration (script 05), on sait dans quelle bande de l'image
     peuvent être les pieds du joueur proche et ceux du joueur du fond ; l'arbitre et les ramasseurs sont
     ailleurs. D'une image à l'autre, on garde la personne la plus proche de la position précédente.
     Pour le joueur du fond, on refuse toute personne dont les pieds tombent « au bord du court » (l'arbitre de
     chaise, perché, y est projeté) : sinon, une fois accroché à l'arbitre au début d'un passage, le suivi ne le
     lâchait plus.
  3. Squelette sur un RECADRAGE AGRANDI autour de chaque joueur : le joueur du fond fait ~80 pixels de haut,
     YOLO ne le trouve que 11 % du temps sur l'image entière, 98 % sur le recadrage agrandi.

Durée : environ 0,15 s par image sans carte graphique : ≈ 5 min pour un point long comme le 18,
≈ 2 h 30 à 3 h 30 pour tout le match. On peut arrêter et relancer : les points déjà faits sont sautés.
Rangement (voir commun.py) : par POINT pour un match sans sous-dossiers (passages du point, d'après le 04) ;
par PASSAGE pour un match à sous-dossiers (TOUS les passages du 03 : pas besoin du MCP).
Résultat : resultats/<match>/06_squelettes/point_XXX.npz, ou resultats/<match>/commun/06_squelettes/passage_XXX.npz
  t (instants) · kp (images, 2 joueurs [0 = proche, 1 = fond], 17 articulations, [x, y, confiance]) · passage
"""
import json
import time

import cv2
import numpy as np
from ultralytics import YOLO

from commun import (DOSSIER_SQUELETTES, fichier_squelettes, PAR_PASSAGE, points_a_traiter, RESULTATS,
                    RESULTATS_COMMUN, vers_metres, Video)

H = np.array(json.load(open(RESULTATS_COMMUN / '05_homographie.json'))['H_pixel_vers_metres'])
if PAR_PASSAGE:                                    # tous les passages du 03 (pas de MCP)
    tous_passages = json.load(open(RESULTATS_COMMUN / '03_passages.json'))
else:                                             # les passages attribués à un point (script 04)
    tous_passages = json.load(open(RESULTATS / '04_passages_points.json'))
video = Video()

# --- bandes de l'image où peuvent se trouver les pieds de chaque joueur (mètres -> pixels avec H inverse)
Hinv = np.linalg.inv(H)
def y_pixel(y_m):
    return float(vers_metres(Hinv, [[5.485, y_m]])[0][1])
ZONES = {0: sorted([y_pixel(7.0), y_pixel(-8.0)]),           # joueur proche : de 7 m dans le court à 8 m derrière
         1: sorted([y_pixel(16.8), y_pixel(23.77 + 8.0)])}   # joueur du fond : idem de son côté
X_MIN, X_MAX = 0.08 * 1920, 0.92 * 1920


def au_bord_du_court(b):
    """Les pieds de la personne (bas du rectangle b) tombent-ils « au bord du court » : dans la longueur du court
    (0 à 23,77 m) mais à plus d'1 m à l'extérieur des couloirs ? C'est là que sont l'ARBITRE DE CHAISE (perché à
    ~2 m : ses pieds, projetés comme s'ils étaient au sol, tombent vers x = 13 m, y = 20 m, dans la bande du joueur
    du fond), les juges et les ramasseurs assis. Même zone que celle que le script 07 juge impossible pour un joueur.
    Appliqué au JOUEUR DU FOND seulement : dans la bande du joueur du bas (-8 à +7 m), personne n'est assis au bord
    du court, et un joueur qui part chercher une balle large y serait perdu (point 97)."""
    x, y = vers_metres(H, [[(b[0] + b[2]) / 2, b[3]]])[0]
    return 0 < y < 23.77 and (x < -1.0 or x > 11.97)

detecteur = YOLO('yolo11n.pt')
pose = YOLO('yolo11s-pose.pt')


def choisir(boites, cote, prec):
    """Parmi les personnes détectées, celle qui est le joueur `cote` (0 = proche, 1 = fond)."""
    y0, y1 = ZONES[cote]
    c = [b for b in boites if y0 <= b[3] <= y1 and X_MIN <= (b[0] + b[2]) / 2 <= X_MAX   # b[3] = bas = pieds
         and not (cote == 1 and au_bord_du_court(b))]       # joueur du fond : jamais l'arbitre de chaise
    if not c:
        return None
    if prec is not None:                                     # suivi : la plus proche de l'image précédente
        pc = np.array([(prec[0] + prec[2]) / 2, prec[3]])
        d = [np.linalg.norm(np.array([(b[0] + b[2]) / 2, b[3]]) - pc) for b in c]
        if min(d) < 250:
            return c[int(np.argmin(d))]
    return max(c, key=lambda b: (b[3] - b[1]) - 0.05 * abs((b[0] + b[2]) / 2 - 960))     # la plus grande, au centre


def squelettes(img, boites):
    """Squelette de chaque joueur, calculé sur un recadrage agrandi puis ramené dans l'image entière."""
    crops, meta = [], []
    for b in boites:
        bw, bh = b[2] - b[0], b[3] - b[1]
        x1 = int(max(0, b[0] - 0.35 * bw)); x2 = int(min(img.shape[1], b[2] + 0.35 * bw))   # marge pour la raquette
        y1 = int(max(0, b[1] - 0.25 * bh)); y2 = int(min(img.shape[0], b[3] + 0.15 * bh))
        cr = img[y1:y2, x1:x2]
        s = max(1.0, 320 / max(1, cr.shape[0]))                                              # agrandi à 320 px de haut
        crops.append(cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)); meta.append((x1, y1, s))
    out = []
    for r, (x1, y1, s) in zip(pose(crops, imgsz=320, conf=0.1, verbose=False) if crops else [], meta):
        if r.keypoints is None or len(r.keypoints) == 0:
            out.append(None); continue
        bx = r.boxes.xyxy.cpu().numpy()
        k = r.keypoints.data.cpu().numpy()[int(np.argmax((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])))].copy()
        k[:, 0] = k[:, 0] / s + x1; k[:, 1] = k[:, 1] / s + y1                               # retour dans l'image
        out.append(k)
    return out


def squelettes_point(passages):
    """Squelettes de toutes les images des passages d'un point."""
    T, KP, PAS = [], [], []
    for p in passages:
        prec = {0: None, 1: None}
        for n, (t, img) in enumerate(video.lire(p['debut'] - 0.5, p['fin'] + 0.3)):
            if n % 3 == 0 or prec[0] is None or prec[1] is None:              # détection une image sur 3
                r = detecteur(img, imgsz=960, classes=[0], conf=0.15, verbose=False)[0]     # classe 0 = personne
                boites = r.boxes.xyxy.cpu().numpy().tolist()
                for c in (0, 1):
                    b = choisir(boites, c, prec[c])
                    if b is not None:
                        prec[c] = b
            cotes = [c for c in (0, 1) if prec[c] is not None]
            kp = np.full((2, 17, 3), np.nan, np.float32)                     # NaN = pas trouvé
            for c, k in zip(cotes, squelettes(img, [prec[c] for c in cotes])):
                if k is not None:
                    kp[c] = k
                    v = k[k[:, 2] > 0.3]
                    if len(v) >= 6:                                          # le rectangle suit le squelette
                        mg = 0.08 * (v[:, 1].max() - v[:, 1].min())
                        prec[c] = [v[:, 0].min() - mg, v[:, 1].min() - mg, v[:, 0].max() + mg, v[:, 1].max() + mg]
                        if c == 1 and au_bord_du_court(prec[c]):   # suivi du joueur du fond parti au bord : oublié,
                            prec[c] = None                   # la détection de l'image suivante choisira à nouveau
            T.append(t); KP.append(kp); PAS.append(p['passage'])
    return np.array(T), np.array(KP), np.array(PAS)


DOSSIER_SQUELETTES.mkdir(exist_ok=True)
if PAR_PASSAGE:          # un fichier par passage du 03
    a_faire = [('passage', p['passage'], [p]) for p in tous_passages
               if not fichier_squelettes(passage=p['passage']).exists()]
else:                    # un fichier par point (passages du point d'après le 04)
    a_faire = [('point', n, [p for p in tous_passages if p['point'] == n]) for n in points_a_traiter(tous_passages)
               if not fichier_squelettes(point=n).exists()]
print(f"{len(a_faire)} {'passage' if PAR_PASSAGE else 'point'}(s) à traiter")
t0 = time.time()
for k, (quoi, num, siens) in enumerate(a_faire, 1):
    T, KP, PAS = squelettes_point(siens)
    np.savez_compressed(fichier_squelettes(**{quoi: num}), t=T, kp=KP, passage=PAS)
    reste = (time.time() - t0) / k * (len(a_faire) - k) / 60
    print(f'{quoi} {num} : {len(T)} images, squelette trouvé {np.mean(np.isfinite(KP[:, 0, 0, 0])):.0%} (proche) / '
          f'{np.mean(np.isfinite(KP[:, 1, 0, 0])):.0%} (fond) — {k}/{len(a_faire)}, reste environ {reste:.0f} min')
