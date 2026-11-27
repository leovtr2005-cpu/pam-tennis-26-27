"""ÉTAPE 4 – Lire le score affiché et relier chaque passage de jeu à un point du MCP, puis couper la
vidéo du point choisi.

Le bandeau en bas à gauche affiche le score AVANT le point ; le MCP donne aussi le score avant chaque
point. En lisant le bandeau au début d'un passage, on sait de quel point il s'agit.
  1. On isole chaque caractère du bandeau (pixels très différents de la couleur du fond).
  2. On apprend un « modèle » de chaque chiffre : Tesseract lit des centaines de caractères isolés, et la
     MOYENNE de tous les « 4 » lus donne un 4 propre (les erreurs de Tesseract se noient dans la moyenne).
  3. On reconnaît chaque caractère par comparaison avec les modèles ; la couleur de la case donne son sens
     (blanc = points, cyan = jeux, bleu marine = sets).
  4. Le score lu est cherché dans la liste des scores du MCP, dans l'ordre du match.
     Un passage sans score lu, seul entre les passages de deux points qui encadrent UN point manquant, reçoit ce
     point (attribution « par position », étape 4a : points 1, 24, 41, 67, 113).
  Contrôle : un point dont la vidéo dure moins de 0,8 s par coup du MCP est signalé (échange incomplet ?) dans
  le champ passage_trop_court, sans être supprimé.

Résultat : resultats/04_passages_points.json (chaque passage avec son numéro de point)
           resultats/04_videos_brutes/point_XXX.mp4 : si on teste sur quelques points (POINTS = [18]),
           la vidéo de chacun (ses passages bout à bout, avec le son). Pour tout le match, c'est le
           script 10 qui fabrique la vidéo résumée.
"""
import collections
import json
import subprocess

import cv2
import numpy as np
import pytesseract

from commun import BANDEAU, POINTS, points_a_traiter, RESULTATS, RESULTATS_COMMUN, Video

# position du bandeau de score (pixels, image 1920x1080) : propre au diffuseur, réglée par match (commun.py, BANDEAU)
ZONE = BANDEAU['ZONE']                 # x, y, largeur, hauteur de la zone découpée
LIGNES_Y = BANDEAU['LIGNES_Y']         # haut de la ligne du joueur 1 et du joueur 2 dans la zone
CHIFFRES_X = BANDEAU['CHIFFRES_X']     # bande où sont les chiffres
SERVEUR_X = BANDEAU['SERVEUR_X']       # zone du petit trait jaune qui indique le serveur
HL = 40                          # hauteur d'une ligne
SAUT_SUSPECT = 10                # au-delà de 10 points d'écart d'un passage à l'autre : on prévient (score mal lu ?)
SECONDES_PAR_COUP = 0.8          # en dessous, la vidéo du point est trop courte pour ses coups : on prévient

# Sous Windows, si Tesseract n'est pas dans le PATH, décommenter et adapter :
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

video = Video()
passages = json.load(open(RESULTATS_COMMUN / '03_passages.json'))
points = json.load(open(RESULTATS / '02_points_mcp.json', encoding='utf-8'))


def caracteres(img, y0):
    """Les caractères d'une ligne du bandeau : liste de (x, largeur, image 16x24 normalisée)."""
    x0, x1 = CHIFFRES_X
    r = img[y0:y0 + HL, x0:x1].astype(np.int16)
    fond = np.median(np.concatenate([r[:4], r[-4:]]), axis=0)        # couleur du fond, colonne par colonne
    masque = (np.abs(r - fond[None]).sum(axis=2) > 110).astype(np.uint8)
    masque[:5] = 0; masque[-5:] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(masque, 8)       # groupes de pixels qui se touchent
    res = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 14 or a < 25:                                         # trop petit : pas un caractère
            continue
        g = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        res.append((x + x0, w, cv2.resize(g * 255, (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32) / 255))
    return sorted(res, key=lambda c: c[0])


def mots(car):
    """Regroupe les caractères proches en nombres (« 15 », « 40 », « AD »)."""
    res, cur, fin = [], [], None
    for c in car:
        if fin is not None and c[0] - fin > 9:
            res.append(cur); cur = []
        cur.append(c); fin = c[0] + c[1]
    return res + ([cur] if cur else [])


def type_case(img, x, y0):
    b, g, r = img[y0 + 2:y0 + 5, int(x):int(x) + 8].reshape(-1, 3).mean(axis=0)
    if min(b, g, r) > 190: return 'points'                           # case blanche
    if b > 150 and g > 120 and r < 120: return 'jeux'                # case cyan
    return 'set'                                                     # case bleu marine


def lire_bandeau(img, modeles):
    lignes = []
    for y0 in LIGNES_Y:
        l = []
        for m in mots(caracteres(img, y0)):
            txt, conf = '', 1.0
            for _, _, g in m:                                        # le modèle le plus proche gagne
                k, d = min(((k, np.abs(v - g).mean()) for k, v in modeles.items()), key=lambda kv: kv[1])
                txt += k; conf = min(conf, 1 - d)
            l.append((txt, type_case(img, m[0][0], y0), conf))
        lignes.append(l)
    if not lignes[0] or not lignes[1] or min(c for l in lignes for *_, c in l) < 0.75:
        return None                                                  # bandeau absent ou illisible
    def part(l):
        return [t for t, k, _ in l if k == 'set'], [t for t, k, _ in l if k == 'jeux'], [t for t, k, _ in l if k == 'points']
    s1, j1, p1 = part(lignes[0]); s2, j2, p2 = part(lignes[1])
    if not j1 and not j2:
        j1, j2 = ['0'], ['0']                                        # début de set : pas encore de case « jeux »
    if len(s1) != len(s2) or len(j1) != 1 or len(j2) != 1 or len(p1) > 1 or len(p2) > 1:
        return None
    if p1 and not p2: p2 = ['40'] if p1[0] == 'AD' else None         # « AD » face à une case vide = AD contre 40
    elif p2 and not p1: p1 = ['40'] if p2[0] == 'AD' else None
    if p1 is None or p2 is None:
        return None
    pts = (p1[0], p2[0]) if p1 else ('0', '0')
    if not set(pts) <= {'0', '15', '30', '40', 'AD'} or not (j1[0].isdigit() and j2[0].isdigit()):
        return None
    return (len(s1), int(j1[0]), int(j2[0]), pts[0], pts[1])


# 1) images du bandeau : au début de chaque passage + 400 images de la caméra principale pour l'apprentissage
debuts = {p['passage']: video.image(p['debut'] + 0.6, crop=ZONE) for p in passages}
T, sim = np.load(RESULTATS_COMMUN / '03_ressemblance.npy')
idx = np.where(sim > 0.85)[0]
idx = idx[np.linspace(0, len(idx) - 1, min(400, len(idx))).astype(int)]
images = [im for im in list(debuts.values()) + [video.image(float(T[k]), crop=ZONE) for k in idx] if im is not None]

# 2) apprentissage des modèles de caractères avec Tesseract
lib = collections.defaultdict(list)
for img in images:
    for y0 in LIGNES_Y:
        for _, _, g in caracteres(img, y0):
            im = 255 - (cv2.resize(g, (32, 48)) > 0.5).astype(np.uint8) * 255
            im = cv2.copyMakeBorder(im, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
            t = pytesseract.image_to_string(im, config='--psm 10 -c tessedit_char_whitelist=0123456789AD').strip()
            if len(t) == 1:
                lib[t].append(g)
modeles = {k: np.mean(v, axis=0) for k, v in lib.items() if len(v) >= 2}
print(f"modèles de caractères appris : {''.join(sorted(modeles))}")

# 3) score avant chaque point du MCP, sous la même forme (sets, jeux J1, jeux J2, points J1, points J2)
cles = [(p['sets_termines'], p['jeux'][0], p['jeux'][1], p['pts'][0], p['pts'][1]) for p in points]

# 4) chaque passage -> le point dont le score correspond, en avançant dans l'ordre du match
curseur = 0
for p in passages:
    lu = lire_bandeau(debuts[p['passage']], modeles) if debuts[p['passage']] is not None else None
    p['score_lu'], p['point'] = lu, None
    if lu:
        cand = [i for i, c in enumerate(cles) if tuple(c) == lu]
        apres = [i for i in cand if i >= curseur]   # un score peut revenir (égalité) : le prochain dans l'ordre
        if apres:
            if apres[0] - curseur > SAUT_SUSPECT:
                print(f"  attention : passage {p['passage']} -> saut du point {points[curseur]['point']} "
                      f"au point {points[apres[0]]['point']} (score mal lu ?)")
            curseur = apres[0]; p['point'] = points[curseur]['point']

# 4a) attribution PAR POSITION : un passage sans score lu (bandeau absent ou illisible, ex. 1er point du match ou
#     d'un set), SEUL entre deux passages de points du MCP qui se suivent à UN point près (a puis a + 2), reçoit le
#     point manquant a + 1, s'il n'a été retrouvé nulle part ailleurs. Les passages déjà attribués ne bougent pas.
numeros = [pt['point'] for pt in points]
retrouves = {p['point'] for p in passages if p['point']}
lus = [i for i, p in enumerate(passages) if p['point']]
par_position = []
for i, p in enumerate(passages):
    if p['point'] is not None or p['score_lu'] is not None:
        continue
    ia = max([j for j in lus if j < i], default=None)             # passage attribué juste avant (None = début)
    ib = min([j for j in lus if j > i], default=None)             # passage attribué juste après
    if ib is None or (ia is not None and ib - ia != 2) or (ia is None and ib != i + 1):
        continue                                                   # pas SEUL entre les deux
    ka = numeros.index(passages[ia]['point']) if ia is not None else -1
    kb = numeros.index(passages[ib]['point'])
    if kb - ka == 2 and numeros[ka + 1] not in retrouves:
        p['point'] = numeros[ka + 1]
        par_position.append((p['passage'], p['point']))
if par_position:
    print('attribués par position (bandeau non lu) : ' + ', '.join(f'passage {a} -> point {b}' for a, b in par_position))

# 4b) contrôle « passage trop court » : la vidéo du point doit durer au moins SECONDES_PAR_COUP s par coup du MCP
#     (la balle met ~1 s à traverser le court). Sinon une partie de l'échange manque (autre caméra, ralenti…) et
#     le script 07 devra serrer les coups (ex. point 181 : 17 coups en 11,5 s). On SIGNALE seulement.
duree = collections.defaultdict(float)
for p in passages:
    if p['point']:
        duree[p['point']] += p['fin'] - p['debut']
nb_coups = {pt['point']: len(pt['coups']) for pt in points}
trop_courts = sorted(n for n, d in duree.items() if nb_coups[n] and d / nb_coups[n] < SECONDES_PAR_COUP)
for p in passages:
    p['passage_trop_court'] = p['point'] in trop_courts
if trop_courts:
    print(f"  attention : passage trop court pour le nombre de coups du MCP (< {SECONDES_PAR_COUP} s par coup), "
          f"échange incomplet dans la vidéo ? points " + ', '.join(f"{n} ({nb_coups[n]} coups en {duree[n]:.1f} s)"
                                                                   for n in trop_courts))
json.dump(passages, open(RESULTATS / '04_passages_points.json', 'w'), indent=1)
trouves = sorted({p['point'] for p in passages if p['point']})
print(f'{sum(1 for p in passages if p["score_lu"])}/{len(passages)} bandeaux lus ; points retrouvés : {trouves}')

# 5) en test (POINTS = [18] par exemple) : découpe de la vidéo de chaque point demandé
#    (ses passages bout à bout, sans les ralentis entre les deux)
if POINTS is not None:
    dossier = RESULTATS / '04_videos_brutes'
    dossier.mkdir(exist_ok=True)
    for num in points_a_traiter(passages):
        mes_passages = [p for p in passages if p['point'] == num]
        morceaux = []
        for k, p in enumerate(mes_passages):
            i, tl = video.localiser(p['debut'])
            out = dossier / f'_tmp_{k}.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{tl:.3f}', '-i', video.fichiers[i], '-t',
                            f"{p['fin'] - p['debut']:.3f}", '-c:v', 'libx264', '-crf', '23', '-c:a', 'aac', str(out)],
                           check=True)
            morceaux.append(out)
        liste = dossier / '_liste.txt'
        liste.write_text(''.join(f"file '{m.name}'\n" for m in morceaux))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(liste), '-c', 'copy',
                        str(dossier / f'point_{num:03d}.mp4')], check=True)
        for m in morceaux + [liste]:
            m.unlink()
        print(f'point {num} : {len(mes_passages)} passage(s) -> resultats/04_videos_brutes/point_{num:03d}.mp4')
