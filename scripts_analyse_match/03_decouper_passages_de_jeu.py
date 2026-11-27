"""ÉTAPE 3 – Découper la vidéo en « passages de jeu » (ce que filme la caméra principale).

Idée : pendant un échange, la réalisation montre presque toujours la vue large derrière le court ; entre
les points ce sont des gros plans, des ralentis, le public. On repère donc les images qui ressemblent à
la vue large.
  1. On lit la vidéo à 2 images/s en vignettes 64x36 en gris (très rapide, assez pour reconnaître un plan).
  2. L'image de référence est trouvée AUTOMATIQUEMENT : la vignette qui a le plus de « sosies » est forcément
     le plan qui revient tout le temps = la caméra principale.
  3. Chaque vignette reçoit un score de ressemblance avec la référence ; les suites de vignettes
     ressemblantes de plus de 3 s forment les passages de jeu.

Résultat : resultats/03_passages.json (début et fin de chaque passage, en secondes depuis le début du match)
           resultats/03_ressemblance.png (graphique du score de ressemblance)
"""
import json
import subprocess

import cv2
import numpy as np

from commun import MORCEAUX, RESULTATS, RESULTATS_COMMUN, Video

TW, TH = 64, 36               # taille des vignettes
SEUIL = 0.75                  # ressemblance minimale pour dire « caméra principale »
DUREE_MIN = 3.0               # un passage dure au moins 3 s

video = Video()
morceaux = MORCEAUX if MORCEAUX is not None else range(len(video.fichiers))


def normaliser(v):
    """Chaque vignette -> vecteur de moyenne 0 et de longueur 1 : le produit scalaire de deux vignettes
    normalisées = leur corrélation (1 = identiques, insensible à la luminosité)."""
    v = v.reshape(len(v), -1).astype(np.float32)
    v -= v.mean(1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    return v


# 1) lecture à 2 images/s en niveaux de gris, réduites en vignettes
T, V = [], []
for i in morceaux:
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video.fichiers[i], '-vf', f'fps=2,scale={TW * 3}:{TH * 3}',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
    n = 0
    while True:
        b = p.stdout.read(TW * TH * 9)
        if len(b) < TW * TH * 9:
            break
        g = np.frombuffer(b, np.uint8).reshape(TH * 3, TW * 3)
        V.append(cv2.resize(g, (TW, TH), interpolation=cv2.INTER_AREA))
        T.append(video.debuts[i] + n / 2.0)       # instant de la vignette dans le match complet
        n += 1
    p.wait()
    print(f'morceau {i} lu ({n} vignettes)')
T, V = np.array(T), np.array(V)

# 2) image de référence automatique
rng = np.random.default_rng(0)
ech = normaliser(V[rng.choice(len(V), size=min(2000, len(V)), replace=False)])
sosies = ((ech @ ech.T) > 0.8).sum(1)              # pour chaque vignette : combien lui ressemblent
centre = ech[np.argmax(sosies)]                    # la plus « entourée » = caméra principale
sim = normaliser(V) @ centre
for _ in range(2):                                 # on affine : référence = médiane des vignettes ressemblantes
    ref = np.median(V[sim > 0.8], axis=0)
    sim = normaliser(V) @ normaliser(ref[None])[0]

# 3) passages = suites de vignettes ressemblantes (trous d'1 s tolérés), d'au moins 3 s
ok = sim > SEUIL
runs, debut = [], None
for k, v in enumerate(list(ok) + [False]):
    if v and debut is None:
        debut = k
    if not v and debut is not None:
        runs.append([debut, k]); debut = None
fus = []
for r in runs:
    if fus and r[0] - fus[-1][1] <= 2 and T[r[0]] - T[fus[-1][1] - 1] < 1.6:
        fus[-1][1] = r[1]                          # trou d'1 s maximum : on recolle
    else:
        fus.append(r)
passages = [{'passage': n, 'debut': float(T[a]), 'fin': float(T[b - 1] + 0.5)}
            for n, (a, b) in enumerate([r for r in fus if (r[1] - r[0]) / 2 >= DUREE_MIN])]
json.dump(passages, open(RESULTATS_COMMUN / '03_passages.json', 'w'), indent=1)
np.save(RESULTATS_COMMUN / '03_ressemblance.npy', np.vstack([T, sim]))
print(f'{len(passages)} passages de jeu, {sum(p["fin"] - p["debut"] for p in passages) / 60:.1f} min au total')

# graphique de contrôle
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(14, 3))
    plt.plot(T / 60, sim, lw=0.6)
    plt.axhline(SEUIL, color='r', ls='--', label=f'seuil {SEUIL}')
    for p in passages:
        plt.axvspan(p['debut'] / 60, p['fin'] / 60, color='g', alpha=0.2)
    plt.xlabel('temps (min)'); plt.ylabel('ressemblance'); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTATS_COMMUN / '03_ressemblance.png', dpi=100)
except ImportError:
    pass
