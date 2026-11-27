"""ÉTAPE 8 – Une vidéo par point : chaque frappe, avec le squelette du frappeur dessiné sur l'image et un
zoom sur lui en haut à droite.

Pour chaque coup (script 07) : 1,2 s avant l'impact à 1,2 s après, en 960x540 (taille réduite pour que
les vidéos de tout le match tiennent dans ≈ 400 Mo).
  - en haut à gauche : « Coup k/N - joueur - type de coup » (labels du MCP) ;
  - le squelette du frappeur (script 06) relié articulation par articulation ;
  - en haut à droite : un zoom x2,5 sur le frappeur, avec son squelette ;
  - le mot IMPACT à l'instant calculé ;
  - en bas : « point fiable » (vert) ou « à vérifier » (rouge), d'après le contrôle qualité du script 07.
Les images dessinées sont envoyées à ffmpeg qui les encode à la volée (aucune image écrite sur le disque).

Les points déjà faits sont sautés (on peut arrêter et relancer).
Résultat : resultats/08_videos_points/point_XXX.mp4 (le script 10 les met bout à bout en une seule vidéo)
"""
import csv
import subprocess

import cv2
import numpy as np

from commun import RESULTATS, RESULTATS_COMMUN, Video

L, H = 960, 540
E = L / 1920                                        # les squelettes sont en pixels de l'image 1920x1080
OS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
      (0, 5), (0, 6)]                               # paires d'articulations à relier (épaule-coude, coude-poignet…)
JAUNE, ORANGE = (0, 230, 255), (0, 140, 255)

video = Video()
import json
nb_coups = {p['point']: len(p['coups']) for p in json.load(open(RESULTATS / '02_points_mcp.json', encoding='utf-8'))}
toutes = list(csv.DictReader(open(RESULTATS / '07_frappes.csv', encoding='utf-8-sig'), delimiter=';'))
dossier = RESULTATS / '08_videos_points'
dossier.mkdir(exist_ok=True)


def dessiner(img, k, ech, dx=0, dy=0, ep=2):
    """Trace le squelette k sur img ; ech = facteur d'échelle, (dx, dy) = décalage (pour le zoom)."""
    p = lambda j: (int(k[j, 0] * ech + dx), int(k[j, 1] * ech + dy))
    for a, b in OS:
        if k[a, 2] > 0.3 and k[b, 2] > 0.3:         # seulement les articulations sûres
            cv2.line(img, p(a), p(b), ORANGE if a in (9, 10) or b in (9, 10) else JAUNE, ep, cv2.LINE_AA)
    for j in range(17):
        if k[j, 2] > 0.3:
            cv2.circle(img, p(j), ep + 1, (255, 255, 255), -1, cv2.LINE_AA)


def texte(img, t, xy, couleur, taille=0.6):
    (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, taille, 2)
    cv2.rectangle(img, (xy[0] - 6, xy[1] - h - 8), (xy[0] + w + 6, xy[1] + 8), (0, 0, 0), -1)
    cv2.putText(img, t, xy, cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, 2, cv2.LINE_AA)


def video_point(num, frappes, sortie):
    d = np.load(RESULTATS_COMMUN / '06_squelettes' / f'point_{num:03d}.npz')
    T, KP = d['t'], d['kp']
    fiable = frappes[0]['point_fiable'] == 'oui'
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{L}x{H}',
                            '-r', '25', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26',
                            '-pix_fmt', 'yuv420p', str(sortie)], stdin=subprocess.PIPE)
    for f in frappes:
        ti, c = float(f['t_impact_s']), int(f['cote'])
        lab = f"Point {num} - coup {f['rang']}/{f['nb_coups']} - {f['joueur']} - {f['type']}"
        if f['balle'] == '1re (faute)':
            lab += ' (1re balle faute)'
        for t, img in video.lire(ti - 1.2, ti + 1.2, taille=(L, H)):
            i = int(np.argmin(np.abs(T - t)))
            if abs(T[i] - t) < 0.06:                    # squelette de cette image, s'il existe
                k = KP[i, c]
                ok = k[:, 2] > 0.3
                if ok.sum() >= 5:
                    dessiner(img, k, E)
                    # zoom : carré autour du frappeur, agrandi, collé en haut à droite
                    cx, cy = k[ok, 0].mean() * E, k[ok, 1].mean() * E
                    cote_carre = max(45, (k[ok, 1].max() - k[ok, 1].min()) * E * 1.4)
                    x0, y0 = int(max(0, cx - cote_carre / 2)), int(max(0, cy - cote_carre / 2))
                    x1, y1 = int(min(L, x0 + cote_carre)), int(min(H, y0 + cote_carre))
                    Z = 190
                    zoom = cv2.resize(img[y0:y1, x0:x1].copy(), (Z, int(Z * (y1 - y0) / max(1, x1 - x0))))
                    zh = min(zoom.shape[0], H - 60)
                    img[45:45 + zh, L - Z - 10:L - 10] = zoom[:zh]
                    cv2.rectangle(img, (L - Z - 10, 45), (L - 10, 45 + zh), JAUNE, 2)
            texte(img, lab, (12, 26), (0, 255, 255))
            texte(img, 'point fiable' if fiable else 'a verifier (detection douteuse)', (12, H - 14),
                  (0, 220, 0) if fiable else (0, 0, 255), 0.5)
            if abs(t - ti) <= 0.06:
                texte(img, 'IMPACT', (12, 64), (0, 0, 255), 0.8)
            enc.stdin.write(img.tobytes())
    enc.stdin.close()
    enc.wait()


par_point = {}
for f in toutes:
    par_point.setdefault(int(f['point']), []).append(f)
fait = 0
for num, frappes in sorted(par_point.items()):
    sortie = dossier / f'point_{num:03d}.mp4'
    if sortie.exists():
        continue
    for f in frappes:
        f['nb_coups'] = nb_coups[num]
    video_point(num, frappes, sortie)
    fait += 1
    print(f'point {num} : {len(frappes)} frappes -> {sortie.name}')
print(f'{fait} vidéo(s) créée(s) dans {dossier}')
