"""ÉTAPE 12 – Trouver les frappes SANS le MCP, passage par passage (1re étape du « Tennis Abstract automatique »).

Le script 07 connaît grâce au MCP le NOMBRE et l'ORDRE des coups : il cherche seulement leurs instants.
Ici, on ne lit NI le MCP (02) NI le lien passage -> point (04) : seulement les passages du 03, la calibration du 05
et les squelettes du 06. On part des mêmes signaux que le 07 :
  - la VITESSE DU POIGNET de chaque joueur (squelettes du script 06), en z-score robuste ;
  - les IMAGES VALIDES (caméra principale + joueur à un endroit possible du court) ;
  - les IMPACTS SONORES de la balle (bonus si un « pop » tombe à ±0,12 s d'un pic).
Puis, pour chaque passage de jeu :
  1. SERVICE : dans les 4 premières secondes, le joueur dont le poignet droit monte le plus haut au-dessus
     de la tête est le serveur ; cet instant est le 1er coup du passage. Les pics d'avant sont ignorés.
     2e SERVICE (1re balle faute puis 2e balle dans le même passage) : plus de DUREE_SERVICE secondes après
     le 1er service, l'image où le MÊME joueur lève le plus haut le bras (au-dessus de SEUIL_SERVICE).
  2. PICS : chaque pic de vitesse du poignet au-dessus de SEUIL_PIC est une frappe candidate.
  3. CHOIX DE LA SUITE (programmation dynamique) : parmi les candidats, on garde la suite de frappes dont la
     SOMME DES SCORES est la plus grande, avec ces règles :
       - deux frappes de suite sont de joueurs DIFFÉRENTS (alternance) ;
       - au moins ECART_MIN secondes entre deux frappes ;
       - s'il y a un service, la suite commence par lui ;
       - le 2e service (facultatif) est la seule exception à l'alternance : il redémarre la suite, mais
         seulement s'il y a AU PLUS 1 frappe entre le 1er service et lui (après une faute, le relanceur ne
         peut renvoyer la balle qu'une fois).
     Pour chaque candidat i : meilleur[i] = son score - PENALITE_FRAPPE + le plus grand meilleur[j] d'un
     candidat j qui peut le précéder. On part du candidat qui a le plus grand meilleur[] et on remonte les « précédents ».
On connaît le CÔTÉ de chaque frappe (joueur du bas ou du haut), pas son NOM : sans le MCP ni la lecture du score,
on ne sait pas qui est de quel côté (les joueurs changent de côté tous les jeux impairs). Le type de coup est
donné par le script 13 ; la comparaison avec le MCP est faite par le script 14.

RÈGLE DU TEST : les seuils ci-dessous ont été réglés en regardant le seul point 18 du match Djokovic–Alcaraz. Ils
sont FIGÉS : on ne les retouche pas pour un autre point ou un autre match, sinon la mesure ne vaut plus rien.

LIMITES de la programmation dynamique (à connaître) :
  - sans pénalité, tous les scores sont positifs (≥ SEUIL_PIC) et la DP préfère les suites LONGUES : un faux pic
    qui s'insère sans casser l'alternance est gardé. La PÉNALITÉ par frappe (PENALITE_FRAPPE) limite ce défaut ;
  - le choix entre deux pics proches du même joueur peut se jouer à rien : au point 18, le coup 10 (733,44 s,
    score 1,00) n'est préféré au faux pic de 733,00 s (score 0,99) qu'à 0,01 près ;
  - un geste bras levé du serveur juste après le retour de son 1er service peut être pris pour un 2e service.
FILTRE « ENDROIT POSSIBLE DU COURT » : une image où les pieds du joueur tombent hors du court (calibration du 05)
est interdite. Si la calibration est fausse pour un cadrage (match Sinner–Zverev : la caméra principale change de
cadrage), de vraies frappes sont rejetées : le bilan les compte (12_bilan.json).

Résultat : resultats/<match>/sans_mcp/12_frappes_auto.csv (une ligne par frappe trouvée : passage, rang dans le
           passage, instant, numéro d'image, côté, score du pic, service) et 12_bilan.json (passages traités,
           frappes, filtre « endroit possible »)
"""
import csv
import json
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

from commun import (FPS, MATCH, numero_image, RESULTATS_COMMUN, RESULTATS_SANS_MCP, squelettes_des_passages,
                    vers_metres, Video)

# ------------------------------------------------------------------ réglages (réglés sur le point 18, FIGÉS)
SR = 16000                 # fréquence du son extrait (16 000 échantillons par seconde)
SEUIL_PIC = 0.8            # hauteur minimale d'un pic (z-score + bonus son) ; la plus faible frappe du 07 vaut 0,99
ECART_MIN = 0.45           # écart minimal (s) entre deux frappes, même de deux joueurs différents
BONUS_SON = 0.5            # ajouté au signal si un impact sonore tombe tout près…
FENETRE_SON = 3            # …à ±3 images, soit ±0,12 s
SEUIL_SERVICE = 0.3        # poignet droit au-dessus du nez d'au moins 0,3 taille de tronc = bras levé
DUREE_SERVICE = 4.0        # on cherche le service dans les 4 premières secondes du passage
# PÉNALITÉ par frappe dans la programmation dynamique (ajoutée le 2026-12-01) : chaque frappe gardée « coûte »
# PENALITE_FRAPPE, donc un pic faible (score < 1,0) n'est gardé que s'il permet d'en garder d'autres. Sans elle, la
# DP gardait tout pic qui s'insérait (45 % de fausses frappes, surtout avant le 1er et après le dernier coup).
# RÉGLÉE SUR LE MATCH 1 SEUL (Djokovic–Alcaraz, tous les points du dataset) : essais 0,25 à 1,5 ; règle de choix
# = le plus de points au bon nombre de coups SANS perdre de frappes retrouvées -> 1,0. Mesurée ensuite UNE fois
# sur le match 2, jamais réglée dessus. Essais rejetés : retirer les frappes sans son en fin de suite, couper
# l'échange à la 1re pause de plus de 2 s (perdent 5 et 25 points de frappes retrouvées).
PENALITE_FRAPPE = 1.0

video = Video()
H = np.array(json.load(open(RESULTATS_COMMUN / '05_homographie.json'))['H_pixel_vers_metres'])
Ts, Ss = np.load(RESULTATS_COMMUN / '03_ressemblance.npy')          # ressemblance avec la caméra principale (script 03)


# ------------------------------------------------------------------ fonctions copiées du script 07 (identiques)
def vitesse_poignet(kp):
    """kp (images, 17, 3) -> vitesse du poignet le plus rapide, en « tailles de tronc par image »."""
    tronc = np.nanmedian(np.linalg.norm(kp[:, [5, 6], :2].mean(1) - kp[:, [11, 12], :2].mean(1), axis=1))
    if not np.isfinite(tronc) or tronc < 5:
        return np.zeros(len(kp))
    w = kp[:, [9, 10], :2].copy()                       # les deux poignets
    w[kp[:, [9, 10], 2] < 0.2] = np.nan                 # positions peu sûres retirées…
    for j in range(2):
        for c in range(2):
            x = w[:, j, c]; ok = np.isfinite(x)
            if ok.sum() > 2:
                w[:, j, c] = np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])   # …et trous bouchés
    with np.errstate(all='ignore'):
        v = np.nanmax(np.linalg.norm(np.diff(w, axis=0, prepend=w[:1]), axis=2), axis=1) / tronc
    return gaussian_filter1d(np.nan_to_num(v), 1.0)     # léger lissage


def hauteur_poignet_droit(k):
    """Hauteur du poignet droit au-dessus du nez, en tailles de tronc (positif = au-dessus de la tête)."""
    if not np.all(k[[0, 5, 6, 11, 12, 10], 2] > 0.2):
        return np.nan
    tronc = np.linalg.norm(k[[5, 6], :2].mean(0) - k[[11, 12], :2].mean(0))
    return (k[0, 1] - k[10, 1]) / max(tronc, 1e-6)


def position_plausible(kp, cote):
    """Pour chaque image : les pieds du joueur sont-ils à un endroit possible ? (sinon le suivi s'est
    accroché à l'arbitre ou à un ramasseur)"""
    a = kp[:, [15, 16], :2].mean(1)                     # milieu des deux chevilles
    ok = (kp[:, [15, 16], 2] > 0.2).all(1)
    x, y = vers_metres(H, np.nan_to_num(a)).T
    yr = (-8, 7) if cote == 0 else (16.8, 31.8)
    res = ok & (x > -2.5) & (x < 13.5) & (y > yr[0]) & (y < yr[1])
    return res & ~((y > 0) & (y < 23.77) & ((x < -1.0) | (x > 11.97)))   # pas assis au bord du court


def impacts_sonores(t0, t1):
    """Instants des « pops » de balle entre t0 et t1."""
    i, tl = video.localiser(t0)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', f'{tl:.3f}', '-i', video.fichiers[i], '-t', f'{t1 - t0:.3f}',
                                   '-vn', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'])
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    y = sosfiltfilt(butter(4, [1500, 7000], btype='band', fs=SR, output='sos'), x)   # garde 1,5-7 kHz
    n = len(y) // 80
    e = 20 * np.log10(np.sqrt((y[:n * 80].reshape(n, 80) ** 2).mean(1) + 1e-12))     # énergie (dB) toutes les 5 ms
    pk, _ = find_peaks(e - median_filter(e, size=200), height=6, distance=70, prominence=5)
    return t0 + pk * 0.005


# ------------------------------------------------------------------ fonctions propres au script 12
def signaux(t, kp, p):
    """Signal de frappe de chaque joueur (comme le 07) : z-score robuste de la vitesse du poignet,
    -5 sur les images interdites, + bonus si un impact sonore coïncide. Renvoie (brut, sig, impacts, rejets) ;
    rejets = bilan du filtre « endroit possible du court » (images et pics écartés), pour le bilan."""
    brut = np.stack([vitesse_poignet(kp[:, 0]), vitesse_poignet(kp[:, 1])])
    sig = brut.copy()
    camera = np.interp(t, Ts, Ss) > 0.6                           # image de la caméra principale ?
    rejets = {'images_camera': 0, 'images_endroit_impossible': 0, 'pics_rejetes': 0}
    for c in (0, 1):
        valide = camera & position_plausible(kp[:, c], c) & (t >= p['debut'] - 0.1)
        valide[:4] = False
        v = sig[c][valide] if valide.any() else sig[c]
        med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-6
        sig[c] = np.clip((sig[c] - med) / (4 * mad), -1, 6)
        # bilan du filtre « endroit possible du court » (ne change RIEN au signal) : images de la caméra principale
        # où les pieds du joueur tombent à un endroit impossible, et pics qui auraient compté sans ce filtre
        cam = camera & (t >= p['debut'] - 0.1)
        cam[:4] = False
        hors = cam & ~valide
        rejets['images_camera'] += int(cam.sum())
        rejets['images_endroit_impossible'] += int(hors.sum())
        pk, _ = find_peaks(np.where(cam, sig[c], -5), height=SEUIL_PIC, distance=int(round(ECART_MIN * FPS)))
        rejets['pics_rejetes'] += int(hors[pk].sum())
        sig[c][~valide] = -5                                      # image interdite
    imp = impacts_sonores(t[0], t[-1])
    bonus = np.zeros(len(t))
    for ti in imp:
        i = int(round((ti - t[0]) * FPS)); bonus[max(0, i - FENETRE_SON):i + FENETRE_SON + 1] = BONUS_SON
    return brut, sig + bonus, imp, rejets


def trouver_service(t, kp):
    """Dans les DUREE_SERVICE premières secondes : l'image où un joueur a le poignet droit le plus haut
    au-dessus de la tête. Renvoie (hauteur, image, côté du serveur), ou None si aucun bras ne se lève."""
    meilleur = None
    for c in (0, 1):
        for j in np.where(t <= t[0] + DUREE_SERVICE)[0]:
            h = hauteur_poignet_droit(kp[j, c])
            if np.isfinite(h) and h > SEUIL_SERVICE and (meilleur is None or h > meilleur[0]):
                meilleur = (h, j, c)
    return meilleur


def trouver_2e_service(t, kp, j_service, cote):
    """2e service (après une 1re balle faute) dans le même passage : plus de DUREE_SERVICE s après le 1er,
    l'image où le MÊME joueur a le poignet droit le plus haut au-dessus de la tête. Renvoie (hauteur, image)
    ou None si le bras ne se lève pas au-dessus de SEUIL_SERVICE."""
    meilleur = None
    for j in np.where(t > t[j_service] + DUREE_SERVICE)[0]:
        h = hauteur_poignet_droit(kp[j, cote])
        if np.isfinite(h) and h > SEUIL_SERVICE and (meilleur is None or h > meilleur[0]):
            meilleur = (h, j)
    return meilleur


def nettoyer(cand):
    """cand : frappes candidates triées dans le temps. Programmation dynamique : renvoie la suite de frappes
    qui a la plus grande SOMME DES SCORES, en respectant l'alternance des joueurs, l'écart minimal ECART_MIN,
    le service en 1er, et la règle du 2e service (voir l'en-tête)."""
    n = len(cand)
    if n == 0:
        return []
    i_serv = next((i for i, f in enumerate(cand) if f['service'] and not f['deuxieme']), None)
    meilleur = [None] * n     # meilleure somme d'une suite qui FINIT par la frappe i (None = impossible)
    precedent = [None] * n    # la frappe juste avant i dans cette meilleure suite
    court = [None] * n        # somme de la suite « 1er service -> i » (au plus 1 frappe après le service)

    def gain(f):              # ce que rapporte la frappe f à la suite : son score moins la pénalité
        return f['score'] - PENALITE_FRAPPE

    def peut_suivre(g, f):    # la frappe f peut-elle venir juste après la frappe g ?
        return g['cote'] != f['cote'] and f['t'] - g['t'] >= ECART_MIN

    for i, f in enumerate(cand):
        if f['deuxieme']:                                         # 2e service : il ne peut suivre que le 1er
            for j in range(i):                                    # service, ou la frappe juste après lui
                if court[j] is not None and f['t'] - cand[j]['t'] >= ECART_MIN:   # (alternance non exigée)
                    s = court[j] + gain(f)
                    if meilleur[i] is None or s > meilleur[i]:
                        meilleur[i], precedent[i] = s, j
            continue
        if i_serv is None or i == i_serv:                         # sans service, une suite peut commencer partout
            meilleur[i] = gain(f)
        if i == i_serv:
            court[i] = gain(f)
            continue
        for j in range(i):                                        # cas normal : le meilleur précédent possible
            if meilleur[j] is not None and peut_suivre(cand[j], f):
                s = meilleur[j] + gain(f)
                if meilleur[i] is None or s > meilleur[i]:
                    meilleur[i], precedent[i] = s, j
        if i_serv is not None and peut_suivre(cand[i_serv], f):  # la suite courte « service -> i »
            court[i] = court[i_serv] + gain(f)

    i = max((k for k in range(n) if meilleur[k] is not None), key=lambda k: meilleur[k])
    suite = []
    while i is not None:                                          # on remonte les précédents…
        suite.append(cand[i])
        i = precedent[i]
    return suite[::-1]                                            # …puis on remet dans l'ordre du temps

# ------------------------------------------------------------------ détection, passage par passage
RESULTATS_SANS_MCP.mkdir(parents=True, exist_ok=True)
lignes, bilan = [], {'match': MATCH, 'passages': 0, 'passages_sans_frappe': 0, 'frappes': 0, 'services': 0,
                     'images_camera': 0, 'images_endroit_impossible': 0, 'pics_rejetes': 0}
for p, t, kp in squelettes_des_passages():
    if len(t) < 5:
        continue
    bilan['passages'] += 1
    brut, sig, imp, rejets = signaux(t, kp, p)
    for k, v in rejets.items():
        bilan[k] += v
    cand, t_depart = [], t[0]
    serv = trouver_service(t, kp)                                 # a) le service d'abord
    if serv:
        _, j, c = serv
        cand.append({'passage': p['passage'], 't': float(t[j]), 'cote': c, 'score': float(sig[c][j]),
                     'service': True, 'deuxieme': False})
        t_depart = t[j]                                           # les pics avant le service sont ignorés
        serv2 = trouver_2e_service(t, kp, j, c)                   # 2e service du même joueur, plus tard ?
        if serv2:
            j2 = serv2[1]
            cand.append({'passage': p['passage'], 't': float(t[j2]), 'cote': c, 'score': float(sig[c][j2]),
                         'service': True, 'deuxieme': True})
    for c in (0, 1):                                              # b) les pics de vitesse du poignet
        pk, _ = find_peaks(sig[c], height=SEUIL_PIC, distance=int(round(ECART_MIN * FPS)))
        cand += [{'passage': p['passage'], 't': float(t[i]), 'cote': c, 'score': float(sig[c][i]),
                  'service': False, 'deuxieme': False} for i in pk if t[i] > t_depart]
    cand.sort(key=lambda f: f['t'])
    frappes = nettoyer(cand)                                      # c) programmation dynamique (meilleure suite)
    bilan['passages_sans_frappe'] += not frappes
    for rang, f in enumerate(frappes, 1):
        lignes.append({'passage': p['passage'], 'rang': rang, 't_impact_s': round(f['t'], 3),
                       'image_impact_num': int(numero_image(f['t'])), 'cote': 'haut' if f['cote'] == 1 else 'bas',
                       'score': round(f['score'], 2), 'service': 'oui' if f['service'] else 'non',
                       'deuxieme_service': 'oui' if f['deuxieme'] else 'non'})
bilan['frappes'] = len(lignes)
bilan['services'] = sum(l['service'] == 'oui' for l in lignes)

with open(RESULTATS_SANS_MCP / '12_frappes_auto.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(lignes[0]), delimiter=';')
    w.writeheader()
    w.writerows(lignes)
(RESULTATS_SANS_MCP / '12_bilan.json').write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding='utf-8')
print(f"{bilan['frappes']} frappes trouvées sans le MCP sur {bilan['passages']} passages "
      f"({bilan['services']} services, {bilan['passages_sans_frappe']} passages sans frappe)")
print(f"filtre « endroit possible du court » : {bilan['images_endroit_impossible']} images sur {bilan['images_camera']} "
      f"de la caméra principale ({bilan['images_endroit_impossible'] / max(1, bilan['images_camera']):.1%}), "
      f"{bilan['pics_rejetes']} pics de frappe rejetés")
print(f'-> {RESULTATS_SANS_MCP}/12_frappes_auto.csv et 12_bilan.json')
