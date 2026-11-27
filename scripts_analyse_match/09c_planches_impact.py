"""ÉTAPE 9c – Mesurer à la main l'erreur sur l'instant d'impact : une planche d'images par frappe.

Le script 07 place l'impact sur le pic de vitesse du poignet ; en regardant les clips, le vrai contact
balle-raquette semble souvent arriver QUELQUES IMAGES AVANT (le poignet va le plus vite pendant l'accompagnement).
Avant de corriger le 07, on mesure ce décalage :
  1. ce script fabrique, pour chaque frappe des points de POINTS_A_MESURER, une planche des 26 images de son clip,
     numérotées de 1 à 26 ; l'image 16 (l'impact actuel) est encadrée en rouge ;
     chaque image est recadrée sur le frappeur À CETTE IMAGE (le cadre suit le joueur, même quand il court) ;
  2. on note à la main, dans impact_reel.csv, le numéro de l'image où la balle touche la raquette
     (colonne image_contact_reelle ; laisser vide si on ne voit pas) ;
  3. on relance ce script : il affiche l'erreur de l'impact (impact - contact réel).
impact_reel.csv n'est JAMAIS écrasé : le script ajoute seulement les frappes qui n'y sont pas encore.

Numéros ABSOLUS : image_contact_reelle (1 à 26) dépend du clip regardé, qui bouge si on change le script 07.
Chaque ligne garde donc image_16_absolue (numéro, dans match_000.mp4, de l'image 16 du clip au moment de la
mesure) ; le contact absolu = image_16_absolue - 16 + image_contact_reelle reste valable quoi qu'il arrive au 07.
L'erreur est calculée AVANT (pic du poignet : colonne t_poignet_s du script 07) et MAINTENANT (impact recalé :
colonne t_impact_s du script 07, lue directement, donc à jour même sans relancer le 09b), point par point puis au total. Une frappe dont le contact tombe HORS du clip se note
directement dans image_contact_absolue (en laissant image_contact_reelle vide) : elle compte alors dans le bilan.
Attention : après un changement du 07, les planches sont refaites sur les nouveaux clips, mais les numéros
déjà notés dans impact_reel.csv restent ceux des anciens clips (c'est voulu : le contact absolu, lui, ne bouge pas).

Résultat : resultats/planches_impact/frappe_PPP_CC.jpg et resultats/planches_impact/impact_reel.csv
"""
import csv

import cv2
import numpy as np

from commun import REGLAGE, RESULTATS, numero_image

DATASET = RESULTATS / '09b_dataset_complet'
sortie = RESULTATS / 'planches_impact'
sortie.mkdir(exist_ok=True)
IMPACT = 16                      # numéro (de 1 à 26) de l'image de l'impact actuel dans les clips
POINTS_A_MESURER = REGLAGE['POINTS_A_MESURER']   # seuls ces points reçoivent des lignes à remplir dans
                                 # impact_reel.csv (et leurs planches) ; réglage du match (commun.py)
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


# 1) les planches des points à mesurer (toujours refaites : c'est rapide)
a_mesurer = [r for r in annotations if int(r['point']) in POINTS_A_MESURER]
for r in a_mesurer:
    n = planche(r)
    if n != 26:
        print(f"  attention : {r['id']} : {n} images dans le clip au lieu de 26")
print(f'{len(a_mesurer)} planches (points {POINTS_A_MESURER}) -> {sortie}')

# 2) impact_reel.csv : créé s'il n'existe pas ; sinon on AJOUTE seulement les frappes absentes (rien n'est effacé)
fichier = sortie / 'impact_reel.csv'
champs = ['id', 'joueur', 'type_coup', 'image_impact_marquee', 'image_16_absolue', 'image_contact_reelle',
          'image_contact_absolue', 'remarque']
deja = set()
if fichier.exists():
    lu = csv.DictReader(open(fichier, encoding='utf-8-sig'), delimiter=';')
    champs = lu.fieldnames                                   # on garde les colonnes du fichier existant
    deja = {l['id'] for l in lu}
nouvelles = [r for r in a_mesurer if r['id'] not in deja]     # seulement les points à mesurer
if nouvelles:
    neuf = not fichier.exists()
    with open(fichier, 'a', newline='', encoding='utf-8-sig' if neuf else 'utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=champs, delimiter=';', extrasaction='ignore', restval='')
        if neuf:
            wr.writeheader()
        for r in nouvelles:
            wr.writerow({'id': r['id'], 'joueur': r['joueur'], 'type_coup': r['type_coup'],
                         'image_impact_marquee': IMPACT, 'image_16_absolue': details[r['id']]['image_impact_num']})
print(f"impact_reel.csv : {len(deja)} frappe(s) déjà présente(s) (non modifiées), {len(nouvelles)} ajoutée(s)")


def contact_absolu(l):
    """Numéro absolu de l'image du contact (dans match_000.mp4), ou None si pas noté."""
    if l.get('image_contact_absolue', '').strip():
        return int(l['image_contact_absolue'])
    if l['image_contact_reelle'].strip() and l.get('image_16_absolue', '').strip():
        return int(l['image_16_absolue']) - IMPACT + int(l['image_contact_reelle'])
    return None


def bilan(nom, e):
    """e = erreur de l'impact en images (impact - contact réel ; positif = impact trop tard)."""
    print(f"  {nom:9s} : erreur moyenne {e.mean():+.2f} · écart-type {e.std():.2f} · "
          f"|erreur| ≤ 1 image : {(np.abs(e) <= 1).sum()}/{len(e)} · ≤ 2 : {(np.abs(e) <= 2).sum()}/{len(e)} · "
          f"pire {np.abs(e).max():.0f}")


# 3) si des contacts ont été notés à la main : l'erreur de l'impact, AVANT (pic du poignet, colonne t_poignet_s
#    du script 07) et MAINTENANT (impact recalé t_impact_s du script 07), point par point puis au total.
#    On lit les deux dans 07_frappes.csv (et non dans le dataset 09b) : le bilan suit le 07 même si le 09b
#    n'a pas été relancé.
frappes07 = {f"frappe_{int(r['point']):03d}_{int(r['rang']):02d}": r
             for r in csv.DictReader(open(RESULTATS / '07_frappes.csv', encoding='utf-8-sig'), delimiter=';')}
poignet = {i: float(r['t_poignet_s']) for i, r in frappes07.items() if r.get('t_poignet_s')}
impact = {i: float(r['t_impact_s']) for i, r in frappes07.items()}
notes = [(l, contact_absolu(l)) for l in csv.DictReader(open(fichier, encoding='utf-8-sig'), delimiter=';')]
notes = [(l, c) for l, c in notes if c is not None and l['id'] in details]
if notes:
    print(f"\nErreur de l'impact (impact - contact réel), en images (1 image = 0,04 s ; positif = impact trop tard).")
    print("  avant = pic du poignet (t_poignet_s du 07) ; maintenant = impact recalé (t_impact_s du 07)")
    for nom, groupe in [(f'point {p}', [x for x in notes if int(x[0]['id'][7:10]) == p])
                        for p in sorted({int(l['id'][7:10]) for l, _ in notes})] + [('TOTAL', notes)]:
        avant = np.array([numero_image(poignet[l['id']]) - c if l['id'] in poignet else int(l['image_16_absolue']) - c
                          for l, c in groupe])
        maintenant = np.array([numero_image(impact[l['id']]) - c if l['id'] in impact
                               else int(details[l['id']]['image_impact_num']) - c for l, c in groupe])
        print(f"\n {nom} ({len(groupe)} frappes notées)")
        bilan('avant', avant)
        bilan('maintenant', maintenant)
        if nom != 'TOTAL':
            print('  détail (avant -> maintenant) : '
                  + ', '.join(f"{l['id'][-2:]} {a:+d}->{m:+d}" for (l, _), a, m in zip(groupe, avant, maintenant)))
else:
    print("Aucun contact noté pour l'instant : remplir image_contact_reelle dans impact_reel.csv puis relancer.")
