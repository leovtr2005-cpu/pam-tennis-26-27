"""ÉTAPE 9c – Mesurer à la main l'erreur sur l'instant d'impact : une planche d'images par frappe.

Le script 07 place l'impact sur le pic de vitesse du poignet ; en regardant les clips, le vrai contact
balle-raquette semble souvent arriver QUELQUES IMAGES AVANT (le poignet va le plus vite pendant l'accompagnement).
Avant de corriger le 07, on mesure ce décalage :
  1. ce script fabrique, pour chaque frappe du dataset (script 09b), une planche des 26 images de son clip,
     numérotées de 1 à 26 ; l'image 16 (l'impact actuel) est encadrée en rouge ;
     chaque image est recadrée sur le frappeur À CETTE IMAGE (le cadre suit le joueur, même quand il court) ;
  2. on note à la main, dans impact_reel.csv, le numéro de l'image où la balle touche la raquette
     (colonne image_contact_reelle ; laisser vide si on ne voit pas) ;
  3. on relance ce script : il affiche le décalage moyen (contact réel - 16).
impact_reel.csv n'est JAMAIS écrasé : le script ajoute seulement les frappes qui n'y sont pas encore.

Résultat : resultats/planches_impact/frappe_PPP_CC.jpg et resultats/planches_impact/impact_reel.csv
"""
import csv

import cv2
import numpy as np

from commun import RESULTATS

DATASET = RESULTATS / '09b_dataset_complet'
sortie = RESULTATS / 'planches_impact'
sortie.mkdir(exist_ok=True)
IMPACT = 16                      # numéro (de 1 à 26) de l'image de l'impact actuel dans les clips
CASE = 192                       # taille d'une image de la planche, en pixels
COLS, RANGS = 7, 4               # 7 x 4 = 28 cases pour 26 images

annotations = list(csv.DictReader(open(DATASET / 'annotations.csv', encoding='utf-8-sig'), delimiter=';'))
details = {r['id']: r for r in csv.DictReader(open(DATASET / 'details_techniques.csv', encoding='utf-8-sig'),
                                               delimiter=';')}
kp = np.load(DATASET / 'keypoints.npz')
squelettes = dict(zip(kp['ids'], kp['keypoints']))      # id -> (26 images, 17 articulations, [x, y, confiance])


def lire_clip(chemin):
    """Toutes les images d'un clip mp4 (BGR)."""
    cap, images = cv2.VideoCapture(str(chemin)), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        images.append(im)
    cap.release()
    return images


def centres(sq, repli):
    """Centre du frappeur sur chaque image (milieu de ses articulations sûres). Images sans squelette :
    centre interpolé entre les images voisines ; aucun squelette du tout : centre du cadre photo (repli)."""
    c = np.full((len(sq), 2), np.nan)
    for j, k in enumerate(sq):
        v = k[k[:, 2] > 0.3]
        if len(v) >= 5:
            c[j] = (v[:, :2].min(0) + v[:, :2].max(0)) / 2
    ok = np.isfinite(c[:, 0])
    if not ok.any():
        return np.tile(repli, (len(sq), 1))
    for d in range(2):
        c[:, d] = np.interp(np.arange(len(sq)), np.where(ok)[0], c[ok, d])
    return c


def planche(r):
    ident = r['id']
    images = lire_clip(DATASET / r['video_brute'])
    x, y, cote = (int(v) for v in details[ident]['cadre_photo_px'].split(','))  # même taille de cadre que la photo
    cs = centres(squelettes[ident], (x + cote / 2, y + cote / 2))
    cases = []
    for j, im in enumerate(images):
        cx, cy = cs[min(j, len(cs) - 1)]
        x0 = int(np.clip(cx - cote / 2, 0, im.shape[1] - cote))              # le cadre suit le joueur…
        y0 = int(np.clip(cy - cote / 2, 0, im.shape[0] - cote))              # …sans sortir de l'image
        case = cv2.resize(im[y0:y0 + cote, x0:x0 + cote], (CASE, CASE), interpolation=cv2.INTER_CUBIC)
        rouge = j + 1 == IMPACT
        cv2.rectangle(case, (0, 0), (52, 34), (0, 0, 0), -1)
        cv2.putText(case, str(j + 1), (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if rouge else (255, 255, 255),
                    2, cv2.LINE_AA)
        if rouge:
            cv2.rectangle(case, (1, 1), (CASE - 2, CASE - 2), (0, 0, 255), 4)
        cases.append(case)
    cases += [np.zeros((CASE, CASE, 3), np.uint8)] * (COLS * RANGS - len(cases))   # cases vides à la fin
    grille = np.vstack([np.hstack(cases[i * COLS:(i + 1) * COLS]) for i in range(RANGS)])
    titre = np.zeros((44, grille.shape[1], 3), np.uint8)
    cv2.putText(titre, f"{ident} - {r['joueur']} - {r['type_coup']} - {r['t_impact_video_hms']} - "
                       f"rouge = impact actuel (image {IMPACT})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(sortie / f'{ident}.jpg'), np.vstack([titre, grille]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(images)


# 1) les planches (toujours refaites : c'est rapide)
for r in annotations:
    n = planche(r)
    if n != 26:
        print(f"  attention : {r['id']} : {n} images dans le clip au lieu de 26")
print(f'{len(annotations)} planches -> {sortie}')

# 2) impact_reel.csv : créé s'il n'existe pas ; sinon on AJOUTE seulement les frappes absentes (rien n'est effacé)
fichier = sortie / 'impact_reel.csv'
champs = ['id', 'joueur', 'type_coup', 'image_impact_marquee', 'image_contact_reelle', 'remarque']
deja = set()
if fichier.exists():
    deja = {l['id'] for l in csv.DictReader(open(fichier, encoding='utf-8-sig'), delimiter=';')}
nouvelles = [r for r in annotations if r['id'] not in deja]
if nouvelles:
    neuf = not fichier.exists()
    with open(fichier, 'a', newline='', encoding='utf-8-sig' if neuf else 'utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=champs, delimiter=';')
        if neuf:
            wr.writeheader()
        for r in nouvelles:
            wr.writerow({'id': r['id'], 'joueur': r['joueur'], 'type_coup': r['type_coup'],
                         'image_impact_marquee': IMPACT, 'image_contact_reelle': '', 'remarque': ''})
print(f"impact_reel.csv : {len(deja)} frappe(s) déjà présente(s) (non modifiées), {len(nouvelles)} ajoutée(s)")

# 3) si des contacts ont été notés à la main : le décalage (contact réel - impact actuel), en images
notes = [l for l in csv.DictReader(open(fichier, encoding='utf-8-sig'), delimiter=';')
         if l['image_contact_reelle'].strip()]
if notes:
    d = np.array([int(l['image_contact_reelle']) - int(l['image_impact_marquee']) for l in notes])
    print(f"\nDécalage contact réel - impact actuel sur {len(d)} frappe(s) notée(s), en images (1 image = 0,04 s) :")
    print(f"  moyenne {d.mean():+.2f} · médiane {np.median(d):+.1f} · écart-type {d.std():.2f} · "
          f"min {d.min():+d} · max {d.max():+d}")
    print(f"  négatif = le vrai contact est AVANT l'impact actuel ; répartition : "
          + ', '.join(f'{v:+d}: {int((d == v).sum())}' for v in sorted(set(d))))
    for groupe in sorted({l['type_coup'] for l in notes}):
        dg = [x for x, l in zip(d, notes) if l['type_coup'] == groupe]
        print(f"  {groupe:14s} : {len(dg):2d} frappe(s), moyenne {np.mean(dg):+.2f}")
else:
    print("Aucun contact noté pour l'instant : remplir image_contact_reelle dans impact_reel.csv puis relancer.")
