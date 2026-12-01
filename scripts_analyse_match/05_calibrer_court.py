"""ÉTAPE 5 – Calibrer le court : trouver la formule qui transforme un pixel en position en mètres.

Le court a des dimensions officielles (23,77 m x 10,97 m). Si on retrouve ses lignes dans l'image, on peut
calculer une HOMOGRAPHIE : une matrice 3x3 qui convertit tout point du sol de l'image en mètres.
  1. Image du court SANS joueurs : médiane pixel par pixel de 15 images de la caméra principale
     (les joueurs bougent, ils disparaissent dans la médiane).
  2. Lignes blanches = pixels peu saturés et très lumineux ; segments droits trouvés par la transformée de Hough.
  3. Lignes de fond (horizontales, la plus longue = proche) et lignes de côté (obliques qui relient les deux
     lignes de fond) -> 4 coins -> 1re homographie. La ligne de fond ÉLOIGNÉE est choisie parmi les lignes
     horizontales candidates : celle dont la calibration retrouve le plus de repères (à égalité : la plus haute).
     Sur Sinner–Zverev, la plus haute ligne détectée sur le court vide était le haut du FILET (8 repères, aucun
     sur la ligne de service) : la calibration paraissait bonne (1 cm d'erreur) mais était fausse.
  4. Elle prédit où sont les couloirs du simple et la ligne de service ; on les cherche là -> 10 points
     -> homographie finale, et erreur mesurée en cm.
  GARDE-FOU : moins de 10 repères -> ARRÊT avec un message. En secours, on peut donner à la main les 4 coins du
  court en pixels dans le réglage du match (COINS_COURT, commun.py) : ils remplacent la détection automatique.

Repère : x de 0 à 10,97 m (0 = couloir de gauche à l'image), y de 0 (ligne de fond proche) à 23,77 m.
Résultat : resultats/05_homographie.json, resultats/05_controle_calibration.jpg (points rouges = repères trouvés)
"""
import json

import cv2
import numpy as np

from commun import REGLAGE, RESULTATS, RESULTATS_COMMUN, Video

LARG, LONG, COULOIR, SERVICE = 10.97, 23.77, 1.37, 5.485


class Pixels:
    """Les pixels blancs de l'image, pour ajuster précisément une droite dessus."""
    def __init__(self, masque):
        ys, xs = np.nonzero(masque)
        self.P = np.stack([xs, ys], 1).astype(np.float32)

    def ajuster(self, p0, p1, tol=7):
        p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        dist = np.abs((self.P - p0) @ n); t = ((self.P - p0) @ d) / (d @ d)
        sel = self.P[(dist < tol) & (t > 0.03) & (t < 0.97)]       # pixels blancs proches du segment
        if len(sel) < 50:
            return None
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([x0, y0]), np.array([vx, vy])               # un point + une direction


def intersection(L1, L2):
    (p, d), (q, e) = L1, L2
    s = np.linalg.solve(np.array([d, -e]).T, q - p)
    return p + s[0] * d


def calibrer(img, coins=None):
    """-> (H pixels->mètres, repères en pixels, repères en mètres, erreur moyenne en cm).
    coins : les 4 coins du court (proche gauche, proche droit, loin gauche, loin droit) en pixels, donnés à la main
    (réglage COINS_COURT du match) ; sinon ils sont trouvés automatiquement."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 70) & (hsv[..., 2] > 170)).astype(np.uint8)     # 1 = pixel de ligne blanche
    Hi = m.shape[0]
    m[:int(0.12 * Hi)] = 0; m[int(0.85 * Hi):] = 0                     # on ignore les pubs et le bandeau
    px = Pixels(m)
    segs = cv2.HoughLinesP(cv2.dilate(m * 255, np.ones((3, 3), np.uint8)), 1, np.pi / 360,
                           threshold=100, minLineLength=100, maxLineGap=40)
    segs = [] if segs is None else np.asarray(segs).reshape(-1, 4).astype(float)
    horiz, obliques = [], []
    for x1, y1, x2, y2 in segs:
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        if ang < 4 or ang > 176: horiz.append((x1, y1, x2, y2))
        elif 20 < ang < 160: obliques.append((x1, y1, x2, y2))
    # segments horizontaux regroupés par hauteur (une ligne peut être coupée en plusieurs segments)
    groupes = []
    for h in sorted(horiz, key=lambda h: (h[1] + h[3]) / 2):
        y = (h[1] + h[3]) / 2
        if groupes and abs(y - groupes[-1]['y']) < 8:
            g = groupes[-1]; g['x0'] = min(g['x0'], h[0], h[2]); g['x1'] = max(g['x1'], h[0], h[2])
        else:
            groupes.append({'y': y, 'x0': min(h[0], h[2]), 'x1': max(h[0], h[2])})
    for g in groupes:
        g['etendue'] = g['x1'] - g['x0']
    if coins is not None:                                              # coins donnés à la main (COINS_COURT)
        c = np.array(coins, float)

        def ligne(a, b):                                               # droite ajustée sur les pixels blancs,
            return px.ajuster(a, b) or (a, (b - a) / np.linalg.norm(b - a))   # sinon la droite entre les 2 coins
        return finir(px, ligne(c[0], c[1]), ligne(c[2], c[3]), ligne(c[0], c[2]), ligne(c[1], c[3]))
    gp = max(groupes, key=lambda g: g['etendue'])                       # ligne de fond proche
    # ligne de fond éloignée : on ESSAIE chaque ligne horizontale assez longue au-dessus de la proche, et on garde
    # celle dont la calibration retrouve le plus de repères (ligne de service comprise) ; à égalité, la plus haute
    # (c'était la règle d'origine). Avant, on prenait d'office la plus haute : sur Sinner–Zverev, c'était le filet.
    candidats = sorted([g for g in groupes if g['y'] < gp['y'] - 0.2 * Hi and g['etendue'] > 0.35 * gp['etendue']],
                       key=lambda g: g['y'])
    resultats = []
    for gl in candidats:
        try:
            resultats.append(essai(px, gp, gl, obliques))
        except Exception:
            continue
    if not resultats:
        raise ValueError('aucune ligne de fond éloignée possible')
    return max(resultats, key=lambda r: len(r[1]))                     # max : le 1er (le plus haut) à égalité


def essai(px, gp, gl, obliques):
    """Calibration avec gp comme ligne de fond proche et gl comme ligne de fond éloignée."""
    Lfp = px.ajuster((gp['x0'], gp['y']), (gp['x1'], gp['y']))
    Lfl = px.ajuster((gl['x0'], gl['y']), (gl['x1'], gl['y']))

    def x_a(s, y):
        x1, y1, x2, y2 = s
        return x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    tp, tl = 0.08 * gp['etendue'], 0.08 * gl['etendue']
    cotes = [s for s in obliques if gp['x0'] - tp <= x_a(s, gp['y']) <= gp['x1'] + tp
             and gl['x0'] - tl <= x_a(s, gl['y']) <= gl['x1'] + tl]    # relie les 2 lignes de fond
    g_, d_ = min(cotes, key=lambda s: x_a(s, gp['y'])), max(cotes, key=lambda s: x_a(s, gp['y']))
    Lg = px.ajuster((x_a(g_, gp['y']), gp['y']), (x_a(g_, gl['y']), gl['y']))
    Ld = px.ajuster((x_a(d_, gp['y']), gp['y']), (x_a(d_, gl['y']), gl['y']))
    return finir(px, Lfp, Lfl, Lg, Ld)


def finir(px, Lfp, Lfl, Lg, Ld):
    """Les 4 lignes du bord du court -> 4 coins -> 1re homographie -> repères prédits cherchés -> homographie finale."""
    coins_img = np.array([intersection(Lfp, Lg), intersection(Lfp, Ld), intersection(Lfl, Lg), intersection(Lfl, Ld)],
                         np.float32)
    coins_m = np.array([[0, 0], [LARG, 0], [0, LONG], [LARG, LONG]], np.float32)
    H0 = cv2.getPerspectiveTransform(coins_m, coins_img)               # mètres -> pixels, pour prédire

    def proj(pts):
        return cv2.perspectiveTransform(np.array([pts], np.float32), H0)[0]
    sL = px.ajuster(*proj([[COULOIR, 0], [COULOIR, LONG]]), tol=10)
    sR = px.ajuster(*proj([[LARG - COULOIR, 0], [LARG - COULOIR, LONG]]), tol=10)
    sv = px.ajuster(*proj([[COULOIR, SERVICE], [LARG - COULOIR, SERVICE]]), tol=10)
    pi, pm = list(coins_img), list(coins_m)
    for La, Lb, m_ in [(Lfp, sL, [COULOIR, 0]), (Lfp, sR, [LARG - COULOIR, 0]), (Lfl, sL, [COULOIR, LONG]),
                       (Lfl, sR, [LARG - COULOIR, LONG]), (sv, sL, [COULOIR, SERVICE]), (sv, sR, [LARG - COULOIR, SERVICE])]:
        if La is not None and Lb is not None:
            pi.append(intersection(La, Lb)); pm.append(m_)
    pi, pm = np.array(pi, np.float32), np.array(pm, np.float32)
    H, _ = cv2.findHomography(pi, pm)                                  # pixels -> mètres, sur 10 points
    err = np.linalg.norm(cv2.perspectiveTransform(pi[None], H)[0] - pm, axis=1).mean() * 100
    return H, pi, pm, float(err)


video = Video()
T, sim = np.load(RESULTATS_COMMUN / '03_ressemblance.npy')
idx = np.where(sim > 0.9)[0]
debut = max(T[idx], key=lambda t0: np.sum((T[idx] >= t0) & (T[idx] < t0 + 600)))   # fenêtre de 10 min la plus fournie
idx = idx[(T[idx] >= debut) & (T[idx] < debut + 600)]
imgs = [video.image(float(T[k])) for k in idx[np.linspace(0, len(idx) - 1, min(15, len(idx))).astype(int)]]
vide = np.median(np.stack([im for im in imgs if im is not None]), axis=0).astype(np.uint8)
cv2.imwrite(str(RESULTATS_COMMUN / '05_court_vide.jpg'), vide)

REPERES_MIN = 10                      # 4 coins + 4 coins du simple + 2 sur la ligne de service
COINS = REGLAGE.get('COINS_COURT')     # en secours : les 4 coins donnés à la main (commun.py), sinon None
essais = []
for im in [vide] + imgs:              # d'abord le court vide ; en secours, chacune des 15 images
    try:
        essais.append(calibrer(im, COINS) + (im,))
        # court vide réussi : on s'arrête. Sinon (ex. Sinner–Zverev : court vide flou, lignes peu blanches), on
        # essaie aussi les 15 images, et on garde celle qui donne le plus de repères puis la plus petite erreur
        if im is vide and essais[-1][3] < 10 and len(essais[-1][1]) >= REPERES_MIN:
            break
    except Exception:
        continue
if essais:
    H, pi, pm, err, im = min(essais, key=lambda e: (-len(e[1]), e[3]))
if not essais or len(pi) < REPERES_MIN:
    raise SystemExit(f"ARRÊT : calibration douteuse ({len(pi) if essais else 0} repères trouvés au lieu de "
                     f"{REPERES_MIN}). Regarder resultats/<match>/05_court_vide.jpg et donner les 4 coins du court en "
                     f"pixels (proche gauche, proche droit, loin gauche, loin droit) dans le réglage du match : "
                     f"COINS_COURT=[(x, y), (x, y), (x, y), (x, y)] (commun.py, MATCHS).")
if COINS:
    print('coins du court donnés à la main (COINS_COURT)')
json.dump({'H_pixel_vers_metres': H.tolist(), 'erreur_moyenne_cm': err}, open(RESULTATS_COMMUN / '05_homographie.json', 'w'),
          indent=1)
vis = im.copy()
for x, y in pi:
    cv2.circle(vis, (int(x), int(y)), 8, (0, 0, 255), -1)
cv2.imwrite(str(RESULTATS_COMMUN / '05_controle_calibration.jpg'), cv2.resize(vis, (960, 540)))
print(f'court calibré sur {len(pi)} points, erreur moyenne {err:.1f} cm -> resultats/05_controle_calibration.jpg')
