"""ÉTAPE 7 – Trouver l'instant exact de chaque frappe et le joueur qui frappe, pour tous les points.

Le MCP donne la LISTE des coups de chaque point dans l'ordre (qui frappe, quel coup) mais AUCUN temps.
On cherche donc les instants dans la vidéo avec deux signaux :
  - la VITESSE DU POIGNET de chaque joueur (squelettes du script 06) : une frappe = un pic ;
  - le BRUIT DE LA BALLE : une montée brusque d'énergie du son entre 1,5 et 7 kHz.
Puis une PROGRAMMATION DYNAMIQUE place les N coups du MCP : chacun sur un pic du bon joueur, dans
l'ordre, avec 0,45 à 3 s entre deux coups, de façon à maximiser la somme des signaux.
Pour le SERVICE, la vitesse du poignet reçoit un gros bonus aux instants où le poignet droit du serveur est au
plus haut, au-dessus de la tête (étape 3b). Avant, un faux pic de vitesse au changement de plan pouvait
attirer le service au tout début du passage, et tout le point était décalé d'un coup (ex. point 4 : le
retour placé 0,5 s AVANT le service). Si le service ne tombe pas sur un bras levé (bras levé pas vu), il est
recalé comme avant sur l'instant où le poignet droit est le plus haut.
Les autres coups sont recalés sur le SON (étape 4b) : le poignet va le plus vite APRÈS le contact, pendant
l'accompagnement (mesuré à la main sur le point 18 : en moyenne 1,6 image trop tard, jusqu'à 8). On prend le pop
de raquette le plus proche du pic du poignet (détecteur fin, 2-8 kHz), moins le retard du son sur l'image (1 image).
Enfin (étape 4c), deux frappes consécutives trop proches (< 0,6 s ; < 0,3 s entre un service et son retour) ou
trop éloignées (> 2 s) sont marquées « a_verifier » : l'une a sans doute été placée sur le mauvais geste.
Qui est en bas de l'image : au début de chaque point, le serveur est celui dont le poignet droit monte
au-dessus de la tête ; tous les points votent pour le côté de départ, puis on suit les changements de côté.
Contrôle qualité : un point est « fiable » si toutes ses frappes (hors service) ont un signal net (score
≥ 0,9) sur une image valide, et si ses coups sont DANS L'ORDRE (chaque coup après le précédent, et au moins
0,3 s entre un service et le coup suivant : sinon tout le point est sans doute décalé -> « non ») ; sinon une frappe a pu être mal placée et décaler les suivantes. Pour les services,
on vérifie seulement que le serveur suivi est à un endroit possible (colonne position_plausible) : sinon le suivi
s'est accroché à quelqu'un d'autre (ex. point 121 : l'arbitre de chaise au lieu du serveur).
Si UNE seule frappe est faible (pas un service, image valide, seul le score est bas), le point est gardé avec
point_fiable = « oui sauf 1 frappe » et cette frappe est marquée a_verifier.
Sinon, un point complet et dans l'ordre est gardé EN PARTIE (« oui sauf N frappes ») si au moins 60 % de ses
frappes sont SÛRES (écarts normaux avec les voisines, frappeur à un endroit possible, et hors service : signal net
sur une image valide et pop de raquette trouvé) ; les N autres passent en a_verifier.
POINTS_ECARTES : points mis en « non » après contrôle à l'oeil, quoi que disent les règles (raison donnée).
Points à plusieurs passages : les passages des LETS (« c » dans le code MCP) sont ignorés (voir l'étape 2).

Résultat : resultats/07_frappes.csv (une ligne par coup : point, rang, joueur, type, instant recalé, instant du
           poignet, recalage [service / son / aucun], score, fiable, a_verifier)
           resultats/07_signaux_point_XXX.png (courbes du 1er point traité : vitesses, sons, frappes placées)
"""
import csv
import json
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from commun import JOUEURS, RESULTATS, Video, points_a_traiter, vers_metres

SR = 16000                     # fréquence du son extrait (16 000 échantillons par seconde)
FPS = 25.0
SEUIL_FIABLE = 0.9
J1_EN_BAS_PAR_DEFAUT = True    # si aucun point ne vote : joueur 1 (Djokovic) en bas au début du match (mesuré sur le point 18)
SR_FIN = 32000                 # fréquence du son pour le détecteur fin (étape 4b)
AVANT_SON, APRES_SON = 8, 5    # fenêtre où l'on cherche le pop de raquette autour du pic du poignet (images)
RETARD_SON = 1                 # retard du son sur l'image dans la vidéo (images), mesuré sur le point 18
ECART_MIN, ECART_MAX = 0.6, 2.0   # écart plausible entre deux frappes consécutives d'un échange (s)
ECART_MIN_RETOUR = 0.3         # sauf service -> retour : sur un service rapide, le retour arrive dès ~0,4 s
BONUS_BRAS_LEVE = 6.0          # bonus du signal d'un SERVICE là où le poignet droit du serveur est au plus haut (3b)
PART_SURES_MIN = 0.6           # point non fiable gardé EN PARTIE si au moins 60 % de ses frappes sont sûres (étape 5)
# points écartés après contrôle à l'oeil (point_fiable = « non » quoi qu'il arrive), avec la raison
POINTS_ECARTES = {
    218: "2e balle ambiguë (10479,50 s ou 10484,26 s)",
    240: "37 coups : étiquettes décalées à partir du coup 13 (désaccord IA/MCP 15/25), début non garanti",
    24: "passage commencé après le service (attribué par position) : à l'image 16 du service, Djokovic attend",
    67: "passage commencé après le service (attribué par position) ; coup 3 placé sur l'arbitre de chaise",
    79: "décalage des étiquettes détecté par désaccord IA/MCP (8/14), confirmé par inversions coup droit/revers",
    156: "décalage des étiquettes détecté par désaccord IA/MCP (6/13), confirmé par inversions coup droit/revers",
}
video = Video()
points = {p['point']: p for p in json.load(open(RESULTATS / '02_points_mcp.json', encoding='utf-8'))}
tous_passages = json.load(open(RESULTATS / '04_passages_points.json'))
H = np.array(json.load(open(RESULTATS / '05_homographie.json'))['H_pixel_vers_metres'])
Ts, Ss = np.load(RESULTATS / '03_ressemblance.npy')          # ressemblance avec la caméra principale (script 03)
dossier_sq = RESULTATS / '06_squelettes'
nums = [n for n in points_a_traiter(tous_passages) if (dossier_sq / f'point_{n:03d}.npz').exists()]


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
    if cote == 0:                    # joueur du bas : personne n'est assis au bord du court dans sa bande, et un
        return res                   # joueur qui court large doit rester valide (comme dans le script 06)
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


def pops_fins(t0, t1):
    """Détecteur de pops PLUS FIN (étape 4b) : instants où l'énergie du son entre 2 et 8 kHz MONTE brusquement
    (et non où elle est forte), mesurée toutes les 2 ms ; jusqu'à un pop toutes les 60 ms, pour que le pop
    de la raquette ne soit pas « mangé » par le rebond de la balle, souvent 0,2 à 0,3 s avant."""
    i, tl = video.localiser(t0)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', f'{tl:.3f}', '-i', video.fichiers[i], '-t', f'{t1 - t0:.3f}',
                                   '-vn', '-ac', '1', '-ar', str(SR_FIN), '-f', 's16le', '-'])
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    y = sosfiltfilt(butter(4, [2000, 8000], btype='band', fs=SR_FIN, output='sos'), x)   # garde 2-8 kHz
    n = int(0.002 * SR_FIN); m = len(y) // n
    e = 10 * np.log10((y[:m * n].reshape(m, n) ** 2).mean(1) + 1e-12)       # énergie (dB) toutes les 2 ms
    au_dessus = e - median_filter(e, size=250)                             # au-dessus du bruit de fond (0,5 s)
    montee = np.maximum(0, au_dessus - uniform_filter1d(np.roll(au_dessus, 3), 5))   # montée sur ~10 ms
    pk, _ = find_peaks(montee, height=8, distance=30)                      # au moins 60 ms entre deux pops
    return t0 + pk * 0.002


def recaler_sur_son(t_poignet, pops):
    """4b) Impact = pop le PLUS PROCHE du pic du poignet (de 8 images avant à 5 images après), moins le retard
    du son sur l'image (1 image, mesuré sur le point 18). Sans pop dans cette fenêtre : on garde le poignet."""
    proches = pops[(pops >= t_poignet - AVANT_SON / FPS) & (pops <= t_poignet + APRES_SON / FPS)]
    if len(proches) == 0:
        return t_poignet, 'aucun'
    return float(proches[np.argmin(np.abs(proches - t_poignet))]) - RETARD_SON / FPS, 'son'


def placer(sigs, ecarts):
    """Programmation dynamique. sigs[k] = score de chaque image pour le coup k (vitesse du poignet du frappeur,
    ou bras levé du serveur pour un service) ; ecarts[k] = (min, max) en s entre le coup k et le coup k+1.
    Renvoie l'image choisie pour chaque coup."""
    N, T, NEG = len(sigs), len(sigs[0]), -1e9
    D = np.full((N, T), NEG); B = np.zeros((N, T), int)
    D[0] = sigs[0]                                        # D[k, i] = meilleur total si le coup k tombe à l'image i
    for k in range(1, N):
        gmin, gmax = int(ecarts[k - 1][0] * FPS), int(ecarts[k - 1][1] * FPS)
        for i in range(gmin, T):
            lo, hi = max(0, i - gmax), i - gmin
            j = lo + int(np.argmax(D[k - 1, lo:hi + 1]))  # meilleur coup précédent placé 0,45 à 3 s avant
            if D[k - 1, j] > NEG / 2:
                D[k, i] = D[k - 1, j] + sigs[k][i]; B[k, i] = j
    i = int(np.argmax(D[-1]))
    if D[-1, i] < NEG / 2:
        return None
    idx = [i]
    for k in range(N - 1, 0, -1):                          # on remonte le chemin
        i = B[k, i]; idx.append(i)
    return idx[::-1]


def charger(num):
    d = np.load(dossier_sq / f'point_{num:03d}.npz')
    return d['t'], d['kp'], d['passage'], [p for p in tous_passages if p['point'] == num]


# 1) côté de départ : chaque point vote (serveur = poignet droit au-dessus de la tête au début du point)
votes = []
for num in nums:
    T_all, KP_all, PAS_all, passages = charger(num)
    m = (PAS_all == passages[0]['passage']) & (T_all <= passages[0]['debut'] + 4)
    h = [np.nanmax([hauteur_poignet_droit(k) for k in KP_all[m, c]] + [-9]) for c in (0, 1)]
    if max(h) > 0.3 and abs(h[0] - h[1]) > 0.3:                      # un seul des deux a le bras levé
        serveur_en_bas = int(np.argmax(h)) == 0
        j1_en_bas = serveur_en_bas == (points[num]['serveur'] == '1')
        votes.append(j1_en_bas != (points[num]['changements_de_cote'] % 2 == 1))   # ramené au début du match
if votes:
    j1_en_bas_depart = bool(np.mean(votes) > 0.5)
    print(f"{JOUEURS['1']} {'en bas' if j1_en_bas_depart else 'en haut'} de l'image au début du match "
          f"(accord {max(np.mean(votes), 1 - np.mean(votes)):.0%} sur {len(votes)} points)")
else:                                                                # aucun serveur au bras levé détecté
    j1_en_bas_depart = J1_EN_BAS_PAR_DEFAUT
    print(f"  attention : aucun point n'a permis de voter -> {JOUEURS['1']} "
          f"{'en bas' if j1_en_bas_depart else 'en haut'} au début du match, d'après J1_EN_BAS_PAR_DEFAUT (à vérifier)")

# 2) placement des frappes, point par point
lignes, ambigus, desordre, partiels, graphique = [], [], [], [], None
for num in nums:
    T_all, KP_all, PAS_all, passages = charger(num)
    coups = points[num]['coups']
    j1_en_bas = j1_en_bas_depart != (points[num]['changements_de_cote'] % 2 == 1)
    cote = {'1': 0 if j1_en_bas else 1, '2': 1 if j1_en_bas else 0}  # 0 = en bas (proche), 1 = en haut (fond)
    # quels coups dans quel passage ?
    #  - 1 passage : tous les coups dedans ;
    #  - LETS : chaque let (« c » au début du code MCP d'une balle de service, ex. « c4f28… ») a souvent son propre
    #    passage, SANS coup (le service est rejoué) : avec autant de passages que de lets + balles servies, on ignore
    #    les passages des lets (points 9, 94, 110, 229, 248) ;
    #  - 1re balle faute : le 1er service seul dans son passage, l'échange (2e balle) dans le dernier passage ;
    #    s'il y a UN passage de trop sans let (ex. point 246 : un passage sans service avant la 1re balle), on prend
    #    les 2 derniers, à condition que le dernier (l'échange) soit le plus long ;
    #  - sinon : découpage trop incertain, point ignoré (« ambigu »).
    faute_1re = coups[0]['balle'] == '1re (faute)'
    code1, code2 = points[num]['code_1re'], points[num]['code_2e']
    lets_1, lets_2 = len(code1) - len(code1.lstrip('c')), len(code2) - len(code2.lstrip('c'))
    tous = list(range(len(coups)))
    le_plus_long = max(passages, key=lambda p: p['fin'] - p['debut'])
    if len(passages) == 1:
        plan = [(passages[0], tous)]
    elif faute_1re and len(passages) == 2:                            # règle d'origine (un let éventuel est
        plan = [(passages[0], [0]), (passages[1], tous[1:])]          # alors dans le même passage que son service)
    elif not faute_1re and len(passages) == lets_1 + 1:
        plan = [(passages[-1], tous)]
    elif faute_1re and len(passages) == lets_1 + 1 + lets_2 + 1:
        plan = [(passages[lets_1], [0]), (passages[-1], tous[1:])]
    elif faute_1re and lets_1 + lets_2 == 0 and len(passages) == 3 and passages[-1] is le_plus_long:
        plan = [(passages[-2], [0]), (passages[-1], tous[1:])]
    else:
        ambigus.append(num)                                           # découpage du point trop incertain
        continue
    lignes_point = []
    for p, idx_coups in plan:
        m = PAS_all == p['passage']
        t, kp = T_all[m], KP_all[m]
        if len(t) < 5:
            continue
        # 3) signal de chaque joueur : vitesse du poignet, comparée à sa vitesse habituelle (z-score robuste)
        sig = np.stack([vitesse_poignet(kp[:, 0]), vitesse_poignet(kp[:, 1])])
        brut = sig.copy()
        camera = np.interp(t, Ts, Ss) > 0.6                           # image de la caméra principale ?
        valides = []
        for c in (0, 1):
            valide = camera & position_plausible(kp[:, c], c) & (t >= p['debut'] - 0.1)
            valide[:4] = False
            v = sig[c][valide] if valide.any() else sig[c]
            med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-6
            sig[c] = np.clip((sig[c] - med) / (4 * mad), -1, 6)
            sig[c][~valide] = -5                                      # image interdite
            valides.append(valide)
        imp = impacts_sonores(t[0], t[-1])
        bonus = np.zeros(len(t))
        for ti in imp:                                                # bonus si un impact sonore coïncide
            i = int(round((ti - t[0]) * FPS)); bonus[max(0, i - 3):i + 4] = 0.5
        sig = sig + bonus
        cotes = [cote[coups[k]['joueur']] for k in idx_coups]
        # 3b) signal de chaque coup. Pour un SERVICE : la vitesse du poignet seule ne suffit pas (un faux pic au
        #     changement de plan l'attirait au début du passage, ex. point 4) ; on ajoute un gros BONUS aux instants
        #     où le poignet droit du serveur est au plus haut au-dessus de la tête (pics de hauteur > 0,3 tronc,
        #     au moins 1 s entre deux, image valide). Pas d'interdiction ailleurs : si le bras levé n'est pas vu
        #     (ex. point 23, 1re balle), le service reste placé sur la vitesse du poignet, puis recalé (étape 4).
        sigs, bras_leve = [], {}
        for k, c in zip(idx_coups, cotes):
            s = sig[c]
            if coups[k]['type'] == 'Service':
                h = np.nan_to_num(np.array([hauteur_poignet_droit(x) for x in kp[:, c]]), nan=-9.0)
                pics, _ = find_peaks(h, height=0.3, distance=int(FPS))
                pics = pics[valides[c][pics]]
                s = s.copy()
                s[pics] += BONUS_BRAS_LEVE
                bras_leve[k] = set(pics.tolist())                     # images « bras levé » de ce service
            sigs.append(s)
        ecarts = [(0.45, 3.0)] * (len(idx_coups) - 1)
        if len(plan) == 1 and faute_1re and len(idx_coups) > 1:
            ecarts[0] = (5.0, 40.0)                                   # 15 à 25 s entre 1re et 2e balle
        res = placer(sigs, ecarts)
        if res is None:
            continue
        fins = pops_fins(t[0], t[-1])                                 # pops du détecteur fin (étape 4b)
        lignes_passage = []
        for i, k, c in zip(res, idx_coups, cotes):
            tt = float(t[i])
            if coups[k]['type'] == 'Service' and i in bras_leve[k]:   # 4) service déjà sur le bras levé (3b)
                t_poignet, recalage = tt, 'service'
            elif coups[k]['type'] == 'Service':                       # 4) recalage du service (ancienne méthode)
                fen = np.where((t >= tt - 0.4) & (t <= tt + 1.6))[0]
                hs = [(hauteur_poignet_droit(kp[j, c]), j) for j in fen]
                hs = [x for x in hs if np.isfinite(x[0])]
                if hs and max(hs)[0] > 0.3:
                    tt = float(t[max(hs)[1]])
                t_poignet, recalage = tt, 'service'
            else:                                                     # 4b) recalage sur le pop de raquette
                t_poignet = tt
                tt, recalage = recaler_sur_son(tt, fins)
            # le frappeur suivi est-il à un endroit possible pour un joueur autour de la frappe (± 5 images) ?
            # (sinon le suivi s'est accroché à l'arbitre de chaise ou à un ramasseur ; vrai aussi pour le SERVICE)
            jj = int(np.argmin(np.abs(t - tt)))
            plausible = position_plausible(kp[max(0, jj - 5):jj + 6, c], c).mean() >= 0.5
            lignes_passage.append({'point': num, 'rang': k + 1, 'joueur': coups[k]['nom'], 'cote': c,
                                   'type': coups[k]['type'], 'balle': coups[k]['balle'],
                                   # 3 décimales : au centième, un temps peut tomber pile entre deux images
                                   # (ex. 750,34 s = 18 758,5 images) et l'image de l'impact devient ambiguë
                                   't_impact_s': round(tt, 3), 't_poignet_s': round(t_poignet, 3), 'recalage': recalage,
                                   'score': round(float(sig[c][i]), 2), 'image_valide': bool(valides[c][i]),
                                   'position_plausible': 'oui' if plausible else 'non'})
        # 4c) écart entre deux frappes consécutives : la balle met du temps à traverser le court ;
        #     trop court ou trop long -> une frappe a sans doute été placée sur le mauvais geste
        for l in lignes_passage:
            l['a_verifier'] = 'non'
        for a, b in zip(lignes_passage, lignes_passage[1:]):
            if a['balle'] == '1re (faute)':                           # 15 à 25 s entre 1re et 2e balle : normal
                continue
            mini = ECART_MIN_RETOUR if a['type'] == 'Service' else ECART_MIN
            if not mini <= b['t_impact_s'] - a['t_impact_s'] <= ECART_MAX:
                a['a_verifier'] = b['a_verifier'] = 'oui'
        lignes_point += lignes_passage
        if graphique is None and len(idx_coups) > 1:
            graphique = (num, t, brut, imp)
    # 5) contrôle qualité du point : toutes les frappes du MCP placées, et chacune avec un signal net
    complet = len(lignes_point) == len(coups)                        # aucun passage sauté
    faibles = [l for l in lignes_point if l['type'] != 'Service' and (l['score'] < SEUIL_FIABLE or not l['image_valide'])]
    faibles += [l for l in lignes_point if l['type'] == 'Service' and l['position_plausible'] == 'non']   # ex. point 121
    # une SEULE frappe faible, pas un service, sur une image valide (seul son score est bas) : on garde le point
    # et on signale cette frappe (l'utilisateur du dataset pourra l'écarter avec a_verifier)
    une_seule = (complet and len(faibles) == 1 and faibles[0]['type'] != 'Service' and faibles[0]['image_valide'])
    # frappes SÛRES (pour garder en partie un point non fiable) : écarts normaux avec ses voisines (étape 4c),
    # frappeur à un endroit possible et, hors service, signal net sur une image valide ET pop de raquette trouvé
    for l in lignes_point:
        l['sure'] = (l['a_verifier'] == 'non' and l['position_plausible'] == 'oui' and
                     (l['type'] == 'Service' or (l['score'] >= SEUIL_FIABLE and l['image_valide'] and l['recalage'] == 'son')))
    part_sures = np.mean([l['sure'] for l in lignes_point]) if lignes_point else 0.0
    en_partie = (complet and not une_seule and bool(faibles) and num not in POINTS_ECARTES
                 and part_sures >= PART_SURES_MIN)
    if une_seule:
        faibles[0]['a_verifier'] = 'oui'
    # GARDE-FOU « ordre des coups » : un coup placé avant le précédent, ou moins de 0,3 s après un service,
    # veut dire que tout le point est sans doute décalé d'un coup -> point « non » (pas seulement a_verifier)
    dans_l_ordre = all(b['t_impact_s'] - a['t_impact_s'] >= (ECART_MIN_RETOUR if a['type'] == 'Service' else 0.0)
                       for a, b in zip(lignes_point, lignes_point[1:]))
    if not dans_l_ordre:
        desordre.append(num)
    # point gardé EN PARTIE : au moins PART_SURES_MIN de frappes sûres -> « oui sauf N frappes », et les N frappes
    # pas sûres passent en a_verifier (ex. point 240 : 37 coups, 3 frappes faibles)
    n_pas_sures = sum(not l['sure'] for l in lignes_point)
    if dans_l_ordre and en_partie:
        partiels.append(num)
        for l in lignes_point:
            if not l['sure']:
                l['a_verifier'] = 'oui'
    for l in lignes_point:
        l['point_fiable'] = ('non' if not dans_l_ordre or num in POINTS_ECARTES else 'oui' if complet and not faibles
                             else 'oui sauf 1 frappe' if une_seule
                             else f"oui sauf {n_pas_sures} frappe{'s' if n_pas_sures > 1 else ''}" if en_partie
                             else 'non')
        del l['sure']
    lignes += lignes_point

with open(RESULTATS / '07_frappes.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()), delimiter=';'); w.writeheader(); w.writerows(lignes)
fiables = {l['point'] for l in lignes if l['point_fiable'] == 'oui'}
sauf1 = {l['point'] for l in lignes if l['point_fiable'] == 'oui sauf 1 frappe'}
gardees = sum(l['point_fiable'].startswith('oui') for l in lignes)
print(f"{len(lignes)} frappes placées sur {len({l['point'] for l in lignes})} points ; points fiables : {len(fiables)} ; "
      f"fiables sauf 1 frappe : {len(sauf1)} ; points ambigus ignorés : {ambigus}")
print(f"frappes des points gardés (oui…) : {gardees}")
print(f"garde-fou « ordre des coups » : {len(desordre)} point(s) mis en « non » : {desordre if desordre else 'aucun'}")
print(f"points gardés en partie (« oui sauf N frappes ») : {partiels if partiels else 'aucun'}")
print('points écartés après contrôle à l oeil (POINTS_ECARTES) : ' + ' ; '.join(f'{n} ({r})' for n, r in POINTS_ECARTES.items()))

# graphique de contrôle d'un point : vitesse du poignet des 2 joueurs, impacts sonores, frappes placées
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    num, t, brut, imp = graphique
    plt.figure(figsize=(16, 4))
    plt.plot(t, brut[0], label='poignet joueur en bas'); plt.plot(t, brut[1], label='poignet joueur en haut')
    for ti in imp:
        plt.axvline(ti, color='0.7', lw=0.8)
    for l in lignes:
        if l['point'] == num and t[0] <= l['t_impact_s'] <= t[-1]:
            plt.axvline(l['t_impact_s'], color='r', ls='--', lw=1)
            plt.text(l['t_impact_s'], plt.ylim()[1] * 0.95, str(l['rang']), color='r', ha='center')
    plt.xlabel('temps dans le match (s)'); plt.ylabel('vitesse (tronc / image)')
    plt.title(f'point {num} — gris = impacts sonores, rouge = frappes placées (numéro du coup)')
    plt.legend(); plt.tight_layout()
    plt.savefig(RESULTATS / f'07_signaux_point_{num:03d}.png', dpi=100)
except (ImportError, TypeError):
    pass
