"""ÉTAPE 9 – Le dataset : une ligne par frappe + son squelette + son clip, pour tous les points.

Pour chaque frappe (script 07) :
  - les labels du MCP (joueur, type de coup, direction, profondeur, issue) et le score avant le point ;
  - l'instant de l'impact et la position du joueur en MÈTRES (pieds 0,6 à 0,2 s avant l'impact,
    convertis avec l'homographie du script 05) ;
  - son squelette autour de l'impact : 26 images (15 avant, 10 après, impact à l'indice 15) ;
  - un clip vidéo de 2,4 s centré sur l'impact, avec le son.
Par défaut on ne garde que les points FIABLES (contrôle qualité du script 07) ; mettre GARDER_DOUTEUX = True
pour tout garder (la colonne point_fiable permet alors de trier).

Résultat : resultats/09_dataset/annotations.csv (s'ouvre dans Excel), keypoints.npz, clips/frappe_PPP_CC.mp4
"""
import csv
import json
import subprocess

import numpy as np

from commun import JOUEURS, RESULTATS, RESULTATS_COMMUN, squelettes_du_point, vers_metres, Video

GARDER_DOUTEUX = False

video = Video()
points = {p['point']: p for p in json.load(open(RESULTATS / '02_points_mcp.json', encoding='utf-8'))}
H = np.array(json.load(open(RESULTATS_COMMUN / '05_homographie.json'))['H_pixel_vers_metres'])
frappes = list(csv.DictReader(open(RESULTATS / '07_frappes.csv', encoding='utf-8-sig'), delimiter=';'))
if not GARDER_DOUTEUX:
    frappes = [f for f in frappes if f['point_fiable'] == 'oui']
sortie = RESULTATS / '09_dataset'
(sortie / 'clips').mkdir(parents=True, exist_ok=True)


def classe(type_coup):
    """18 types du MCP -> 5 classes pour l'IA."""
    if type_coup in ('Service', 'Coup droit', 'Revers'):
        return type_coup
    return 'Slice' if type_coup.startswith('Slice') else 'Autre'


lignes, fenetres, squelettes = [], [], {}
for f in frappes:
    num, rang, c, ti = int(f['point']), int(f['rang']), int(f['cote']), float(f['t_impact_s'])
    if num not in squelettes:
        squelettes[num] = squelettes_du_point(num, json.load(open(RESULTATS / '04_passages_points.json')))[:2]
    T, KP = squelettes[num]
    pt = points[num]
    cp = pt['coups'][rang - 1]
    i = int(np.argmin(np.abs(T - ti)))                       # image de l'impact
    # position au sol : milieu des chevilles, médiane de 0,6 à 0,2 s avant l'impact
    pieds = KP[max(0, i - 15):max(1, i - 5), c][:, [15, 16]]
    pieds = pieds[(pieds[:, :, 2] > 0.3).all(axis=1)]
    x_m = y_m = ''
    if len(pieds):
        x_m, y_m = (round(float(v), 2) for v in vers_metres(H, [np.median(pieds[:, :, :2].mean(1), axis=0)])[0])
    # squelette de -15 à +10 images autour de l'impact (NaN si en dehors du passage)
    w = np.full((26, 17, 3), np.nan, np.float32)
    lo = i - 15
    src = KP[max(0, lo):min(len(KP), i + 11), c]
    w[max(0, lo) - lo:max(0, lo) - lo + len(src)] = src
    fenetres.append(w)
    ident = f'frappe_{num:03d}_{rang:02d}'
    lignes.append({'id': ident, 'point': num, 'n_coup_dans_point': rang, 'joueur': cp['nom'],
                   'position_image': 'proche' if c == 0 else 'fond', 'classe': classe(cp['type']),
                   'type_coup': cp['type'], 'direction': cp['direction'], 'profondeur': cp['profondeur'],
                   'balle': cp['balle'], 'faute': cp['faute'], 'fin': cp['fin'],
                   'set': pt['sets_termines'] + 1, 'jeux_j1_j2': f"{pt['jeux'][0]}-{pt['jeux'][1]}",
                   'score_jeu_serveur_dabord': pt['score_serveur'], 'serveur': JOUEURS[pt['serveur']],
                   't_impact_s': ti, 'x_m': x_m, 'y_m': y_m, 'score_detection': f['score'],
                   'point_fiable': f['point_fiable'], 'clip': f'clips/{ident}.mp4'})
    # clip de 2,4 s centré sur l'impact, en 1280x720 avec le son (sauté s'il existe déjà)
    clip = sortie / 'clips' / f'{ident}.mp4'
    if not clip.exists():
        k, tl = video.localiser(ti - 1.2)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{max(0, tl):.3f}', '-i', video.fichiers[k], '-t', '2.4',
                        '-vf', 'scale=1280:720', '-c:v', 'libx264', '-crf', '26', '-preset', 'veryfast', '-c:a', 'aac',
                        str(clip)], check=True)
    if len(lignes) % 100 == 0:
        print(f'{len(lignes)}/{len(frappes)} frappes')

with open(sortie / 'annotations.csv', 'w', newline='', encoding='utf-8-sig') as fh:     # utf-8-sig : accents OK dans Excel
    wr = csv.DictWriter(fh, fieldnames=list(lignes[0].keys()), delimiter=';'); wr.writeheader(); wr.writerows(lignes)
np.savez_compressed(sortie / 'keypoints.npz', ids=np.array([l['id'] for l in lignes]), keypoints=np.array(fenetres))
print(f"{len(lignes)} frappes sur {len({l['point'] for l in lignes})} points -> {sortie} (annotations.csv, keypoints.npz, clips/)")
