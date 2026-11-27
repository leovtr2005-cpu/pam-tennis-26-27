"""ÉTAPE 12 – Trouver les frappes SANS le MCP (premier « Tennis Abstract automatique »), puis comparer au script 07.

Le script 07 connaît grâce au MCP le NOMBRE et l'ORDRE des coups : il cherche seulement leurs instants.
Ici, on ne lit PAS le MCP (02_points_mcp.json). On part des mêmes signaux que le 07 :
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
     Pour chaque candidat i : meilleur[i] = son score + le plus grand meilleur[j] d'un candidat j qui peut le
     précéder. On part du candidat qui a le plus grand meilleur[] et on remonte les « précédents ».
Enfin on compare à resultats/07_frappes.csv : une frappe automatique est « juste » si une frappe du 07 du
même joueur (même côté du court) tombe à ±TOLERANCE seconde.

ATTENTION : les seuils ci-dessous (SEUIL_PIC, ECART_MIN…) ont été réglés en regardant le point 18.
Le score obtenu sur le point 18 est donc OPTIMISTE (on a réglé et évalué sur les mêmes données).
Pour savoir ce que vaut vraiment la méthode, il faudra la lancer sur d'autres points SANS changer les seuils.

ATTENTION aussi : le 07 n'est pas une vérité parfaite. « Juste » veut dire « d'accord avec le 07 ».

LIMITES de la programmation dynamique (à connaître) :
  - tous les scores gardés sont positifs (≥ SEUIL_PIC), donc la DP préfère les suites LONGUES : un faux pic
    qui s'insère sans casser l'alternance sera gardé ;
  - le choix entre deux pics proches du même joueur peut se jouer à rien : au point 18, le coup 10 (733,44 s,
    score 1,00) n'est préféré au faux pic de 733,00 s (score 0,99) qu'à 0,01 près ;
  - un smash ne peut plus être pris pour un 2e service (il arrive après plusieurs frappes), mais un geste bras
    levé du serveur juste après le retour de son 1er service (ex. : il frappe la balle de retour au lieu de
    la laisser passer) pourrait l'être. Le point 18 ne contient pas de 2e service dans le même passage
    (la 1re balle faute est au passage 18, la 2e au passage 19) : ce cas n'a pas encore été vérifié.

Résultat : resultats/12_frappes_auto.csv (une ligne par frappe trouvée : point, passage, rang, instant,
           côté, joueur, score du pic, service oui/non)
           resultats/12_comparaison_point_XXX.png (un graphique par point : vitesses des poignets,
           frappes du 07 en rouge, frappes automatiques en bleu)
"""
import csv
import json
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

from commun import FPS, JOUEURS, points_a_traiter, REGLAGE, RESULTATS, RESULTATS_COMMUN, vers_metres, Video

# ------------------------------------------------------------------ réglages (réglés sur le point 18)
SR = 16000                 # fréquence du son extrait (16 000 échantillons par seconde)
SEUIL_PIC = 0.8            # hauteur minimale d'un pic (z-score + bonus son) ; la plus faible frappe du 07 vaut 0,99
ECART_MIN = 0.45           # écart minimal (s) entre deux frappes, même de deux joueurs différents
BONUS_SON = 0.5            # ajouté au signal si un impact sonore tombe tout près…
FENETRE_SON = 3            # …à ±3 images, soit ±0,12 s
SEUIL_SERVICE = 0.3        # poignet droit au-dessus du nez d'au moins 0,3 taille de tronc = bras levé
DUREE_SERVICE = 4.0        # on cherche le service dans les 4 premières secondes du passage
TOLERANCE = 0.25           # comparaison avec le 07 : même joueur à ±0,25 s
# Qui est en haut de l'image ? Le 07 le déduit du MCP (serveur + changements de côté). Sans le MCP, on le
# règle à la main, par match (commun.py, J1_EN_HAUT_SANS_MCP) : vrai pour le point de réglage (18 ici) ; les
# joueurs changent de côté tous les jeux impairs, donc pour d'autres points les NOMS peuvent être faux (la
# comparaison, elle, se fait par côté et reste juste).
J1_EN_HAUT = REGLAGE['J1_EN_HAUT_SANS_MCP']

video = Video()
tous_passages = json.load(open(RESULTATS / '04_passages_points.json'))
H = np.array(json.load(open(RESULTATS_COMMUN / '05_homographie.json'))['H_pixel_vers_metres'])
Ts, Ss = np.load(RESULTATS_COMMUN / '03_ressemblance.npy')          # ressemblance avec la caméra principale (script 03)
dossier_sq = RESULTATS_COMMUN / '06_squelettes'
nums = [n for n in points_a_traiter(tous_passages) if (dossier_sq / f'point_{n:03d}.npz').exists()]
if not nums:
    raise SystemExit('Aucun squelette trouvé dans resultats/06_squelettes : lancer d\'abord le script 06.')
NOM = {1: JOUEURS['1'] if J1_EN_HAUT else JOUEURS['2'],   # côté 1 = en haut (fond de l'image)
       0: JOUEURS['2'] if J1_EN_HAUT else JOUEURS['1']}   # côté 0 = en bas (près de la caméra)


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
    -5 sur les images interdites, + bonus si un impact sonore coïncide. Renvoie (brut, sig, impacts)."""
    brut = np.stack([vitesse_poignet(kp[:, 0]), vitesse_poignet(kp[:, 1])])
    sig = brut.copy()
    camera = np.interp(t, Ts, Ss) > 0.6                           # image de la caméra principale ?
    for c in (0, 1):
        valide = camera & position_plausible(kp[:, c], c) & (t >= p['debut'] - 0.1)
        valide[:4] = False
        v = sig[c][valide] if valide.any() else sig[c]
        med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-6
        sig[c] = np.clip((sig[c] - med) / (4 * mad), -1, 6)
        sig[c][~valide] = -5                                      # image interdite
    imp = impacts_sonores(t[0], t[-1])
    bonus = np.zeros(len(t))
    for ti in imp:
        i = int(round((ti - t[0]) * FPS)); bonus[max(0, i - FENETRE_SON):i + FENETRE_SON + 1] = BONUS_SON
    return brut, sig + bonus, imp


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

    def peut_suivre(g, f):    # la frappe f peut-elle venir juste après la frappe g ?
        return g['cote'] != f['cote'] and f['t'] - g['t'] >= ECART_MIN

    for i, f in enumerate(cand):
        if f['deuxieme']:                                         # 2e service : il ne peut suivre que le 1er
            for j in range(i):                                    # service, ou la frappe juste après lui
                if court[j] is not None and f['t'] - cand[j]['t'] >= ECART_MIN:   # (alternance non exigée)
                    s = court[j] + f['score']
                    if meilleur[i] is None or s > meilleur[i]:
                        meilleur[i], precedent[i] = s, j
            continue
        if i_serv is None or i == i_serv:                         # sans service, une suite peut commencer partout
            meilleur[i] = f['score']
        if i == i_serv:
            court[i] = f['score']
            continue
        for j in range(i):                                        # cas normal : le meilleur précédent possible
            if meilleur[j] is not None and peut_suivre(cand[j], f):
                s = meilleur[j] + f['score']
                if meilleur[i] is None or s > meilleur[i]:
                    meilleur[i], precedent[i] = s, j
        if i_serv is not None and peut_suivre(cand[i_serv], f):  # la suite courte « service -> i »
            court[i] = court[i_serv] + f['score']

    i = max((k for k in range(n) if meilleur[k] is not None), key=lambda k: meilleur[k])
    suite = []
    while i is not None:                                          # on remonte les précédents…
        suite.append(cand[i])
        i = precedent[i]
    return suite[::-1]                                            # …puis on remet dans l'ordre du temps


# ------------------------------------------------------------------ 1) détection, point par point
lignes, resultats_points = [], []
for num in nums:
    d = np.load(dossier_sq / f'point_{num:03d}.npz')
    T_all, KP_all, PAS_all = d['t'], d['kp'], d['passage']
    frappes, candidats, morceaux = [], [], []
    for p in [p for p in tous_passages if p['point'] == num]:
        m = PAS_all == p['passage']
        t, kp = T_all[m], KP_all[m]
        if len(t) < 5:
            continue
        brut, sig, imp = signaux(t, kp, p)
        cand, t_depart = [], t[0]
        serv = trouver_service(t, kp)                             # a) le service d'abord
        if serv:
            _, j, c = serv
            cand.append({'passage': p['passage'], 't': float(t[j]), 'cote': c, 'score': float(sig[c][j]),
                         'service': True, 'deuxieme': False})
            t_depart = t[j]                                       # les pics avant le service sont ignorés
            serv2 = trouver_2e_service(t, kp, j, c)               # 2e service du même joueur, plus tard ?
            if serv2:
                j2 = serv2[1]
                cand.append({'passage': p['passage'], 't': float(t[j2]), 'cote': c, 'score': float(sig[c][j2]),
                             'service': True, 'deuxieme': True})
        for c in (0, 1):                                          # b) les pics de vitesse du poignet
            pk, _ = find_peaks(sig[c], height=SEUIL_PIC, distance=int(round(ECART_MIN * FPS)))
            cand += [{'passage': p['passage'], 't': float(t[i]), 'cote': c, 'score': float(sig[c][i]),
                      'service': False, 'deuxieme': False} for i in pk if t[i] > t_depart]
        cand.sort(key=lambda f: f['t'])
        candidats += cand
        frappes += nettoyer(cand)                                 # c) programmation dynamique (meilleure suite)
        morceaux.append({'passage': p['passage'], 't': t, 'brut': brut, 'imp': imp})
    for rang, f in enumerate(frappes, 1):
        lignes.append({'point': num, 'passage': f['passage'], 'rang': rang, 't_impact_s': round(f['t'], 2),
                       'cote': f['cote'], 'joueur': NOM[f['cote']], 'score': round(f['score'], 2),
                       'service': 'oui' if f['service'] else 'non'})
    resultats_points.append((num, frappes, candidats, morceaux))

with open(RESULTATS / '12_frappes_auto.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['point', 'passage', 'rang', 't_impact_s', 'cote', 'joueur', 'score', 'service'],
                       delimiter=';')
    w.writeheader(); w.writerows(lignes)
print(f"{len(lignes)} frappes trouvées sans le MCP sur {len(nums)} point(s) -> resultats/12_frappes_auto.csv")
if nums != [18]:
    print(f"  attention : J1_EN_HAUT_SANS_MCP (commun.py) est réglé pour le point 18 ; les noms des autres points peuvent être faux")


# ------------------------------------------------------------------ 2) comparaison avec le script 07
def comparer(frappes, candidats, morceaux, refs):
    """Associe chaque frappe automatique à une frappe du 07 (même côté, ±TOLERANCE s), une seule fois chacune,
    les paires les plus proches d'abord. Renvoie le tableau côte à côte (lignes triées dans le temps)."""
    paires = sorted((abs(a['t'] - r['t']), ia, ir) for ia, a in enumerate(frappes) for ir, r in enumerate(refs)
                    if a['cote'] == r['cote'] and abs(a['t'] - r['t']) <= TOLERANCE)
    a_vers_r, r_pris = {}, set()
    for _, ia, ir in paires:
        if ia not in a_vers_r and ir not in r_pris:
            a_vers_r[ia] = ir; r_pris.add(ir)
    tableau = []
    for ia, ir in a_vers_r.items():                               # frappes justes
        tableau.append({'t': refs[ir]['t'], 'ref': refs[ir], 'auto': frappes[ia], 'etat': 'juste', 'remarque': ''})
    for ir, r in enumerate(refs):                                 # frappes manquées
        if ir not in r_pris:
            retiree = any(c['cote'] == r['cote'] and abs(c['t'] - r['t']) <= TOLERANCE for c in candidats)
            tableau.append({'t': r['t'], 'ref': r, 'auto': None, 'etat': 'manquée',
                            'remarque': 'pic retiré au nettoyage' if retiree else f'aucun pic ≥ {SEUIL_PIC}'})
    for ia, a in enumerate(frappes):                              # fausses frappes : expliquées ou vraies erreurs ?
        if ia in a_vers_r:
            continue
        m = next(m for m in morceaux if m['passage'] == a['passage'])
        dans_passage = sorted((r for r in refs if m['t'][0] <= r['t'] <= m['t'][-1]), key=lambda r: r['t'])
        if dans_passage and a['t'] > dans_passage[-1]['t']:       # après le dernier coup compté par le MCP
            if dans_passage[-1]['balle'] == '1re (faute)':
                etat, rq = 'fausse expliquée', 'retour de la 1re balle faute (geste réel non compté par le MCP)'
            else:
                etat, rq = 'fausse expliquée', 'après le dernier coup du MCP (geste hors échange, à vérifier)'
        elif dans_passage and a['t'] < dans_passage[0]['t']:
            etat, rq = 'fausse expliquée', 'avant le 1er coup du MCP (geste hors échange, à vérifier)'
        elif not dans_passage:
            etat, rq = 'fausse expliquée', 'passage sans coup du MCP'
        else:
            etat, rq = 'fausse erreur', 'pic au milieu de l\'échange (geste sans frappe ?)'
        tableau.append({'t': a['t'], 'ref': None, 'auto': a, 'etat': etat, 'remarque': rq})
    return sorted(tableau, key=lambda x: x['t'])


refs_tous = {}
f07 = RESULTATS / '07_frappes.csv'
if f07.exists():
    for r in csv.DictReader(open(f07, encoding='utf-8-sig'), delimiter=';'):
        refs_tous.setdefault(int(r['point']), []).append({'rang': int(r['rang']), 't': float(r['t_impact_s']),
                                                          'cote': int(r['cote']), 'joueur': r['joueur'],
                                                          'type': r['type'], 'balle': r['balle']})
else:
    print('  pas de resultats/07_frappes.csv : lancer le script 07 pour avoir la comparaison')

total = {'ref': 0, 'juste': 0, 'manquée': 0, 'fausse expliquée': 0, 'fausse erreur': 0, 'ecarts': []}
tableaux = {}
for num, frappes, candidats, morceaux in resultats_points:
    refs = refs_tous.get(num)
    if not refs:
        print(f"\npoint {num} : aucune frappe du 07 pour comparer")
        continue
    tableau = comparer(frappes, candidats, morceaux, refs)
    tableaux[num] = tableau
    n = {e: sum(1 for x in tableau if x['etat'] == e) for e in ('juste', 'manquée', 'fausse expliquée', 'fausse erreur')}
    ecarts = [abs(x['auto']['t'] - x['ref']['t']) for x in tableau if x['etat'] == 'juste']
    total['ref'] += len(refs); total['ecarts'] += ecarts
    for e in n:
        total[e] += n[e]
    print(f"\n=== point {num} : {n['juste']} frappes trouvées sur {len(refs)} (07) ; {len(frappes)} frappes automatiques")
    ecart_txt = f"{np.mean(ecarts):.3f} s" if ecarts else "—"
    print(f"    manquées : {n['manquée']}   fausses expliquées : {n['fausse expliquée']}   "
          f"vraies erreurs : {n['fausse erreur']}   écart moyen : {ecart_txt}")
    print(f"    {'n°07':>4} {'t 07':>7} {'joueur 07':<9} {'coup 07':<13}| {'t auto':>7} {'joueur auto':<11} "
          f"{'score':>5} {'serv':<4} {'écart':>6} | {'état':<16} remarque")
    for x in tableau:
        r, a = x['ref'], x['auto']
        g = f"{r['rang']:>4} {r['t']:>7.2f} {r['joueur']:<9} {r['type']:<13}" if r else f"{'':>4} {'':>7} {'':<9} {'':<13}"
        dr = f"{a['t']:>7.2f} {NOM[a['cote']]:<11} {a['score']:>5.2f} {'oui' if a['service'] else 'non':<4}" if a \
            else f"{'':>7} {'':<11} {'':>5} {'':<4}"
        ec = f"{a['t'] - r['t']:>+6.2f}" if (a and r) else f"{'':>6}"
        print(f"    {g}| {dr} {ec} | {x['etat']:<16} {x['remarque']}")

if len(tableaux) > 1:
    print(f"\n=== TOTAL sur {len(tableaux)} points : {total['juste']} frappes trouvées sur {total['ref']} ; "
          f"manquées {total['manquée']}, fausses expliquées {total['fausse expliquée']}, "
          f"vraies erreurs {total['fausse erreur']}, écart moyen {np.mean(total['ecarts']):.3f} s")


# ------------------------------------------------------------------ 3) graphique de contrôle, un par point
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    for num, frappes, candidats, morceaux in resultats_points:
        refs = refs_tous.get(num, [])
        largeurs = [max(m['t'][-1] - m['t'][0], 1.0) for m in morceaux]
        fig, axes = plt.subplots(1, len(morceaux), figsize=(18, 4.5), sharey=True, squeeze=False,
                                 gridspec_kw={'width_ratios': largeurs})
        for ax, m in zip(axes[0], morceaux):
            t = m['t']
            ax.plot(t, m['brut'][0], color='tab:green', lw=1)
            ax.plot(t, m['brut'][1], color='tab:orange', lw=1)
            for r in refs:                                        # frappes du 07 : rouge pointillé
                if t[0] <= r['t'] <= t[-1]:
                    ax.axvline(r['t'], color='r', ls='--', lw=1.2)
            for a in frappes:                                     # frappes automatiques : bleu
                if a['passage'] == m['passage']:
                    ax.axvline(a['t'], color='b', lw=1.2, alpha=0.7)
                    ax.text(a['t'], 0.97, 'S' if a['service'] else ('H' if a['cote'] == 1 else 'B'), color='b',
                            ha='center', va='top', fontsize=8, transform=ax.get_xaxis_transform())
            ax.set_title(f"passage {m['passage']}", fontsize=9)
            ax.set_xlabel('temps dans le match (s)')
        axes[0][0].set_ylabel('vitesse du poignet (tronc / image)')
        legende = [Line2D([], [], color='tab:green', label=f'poignet en bas ({NOM[0]})'),
                   Line2D([], [], color='tab:orange', label=f'poignet en haut ({NOM[1]})'),
                   Line2D([], [], color='r', ls='--', label='frappes du 07 (avec MCP)'),
                   Line2D([], [], color='b', label='frappes automatiques (S = service, H/B = joueur en haut/bas)')]
        axes[0][-1].legend(handles=legende, loc='upper right', fontsize=8)
        fig.suptitle(f'point {num} — frappes trouvées sans le MCP (bleu) et par le script 07 (rouge)')
        fig.tight_layout()
        fig.savefig(RESULTATS / f'12_comparaison_point_{num:03d}.png', dpi=100)
        plt.close(fig)
    print(f"\ngraphiques : resultats/12_comparaison_point_XXX.png ({len(resultats_points)} fichier(s))")
except ImportError:
    pass
