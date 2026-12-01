"""Le MODÈLE DE COUPS, commun aux scripts 11 (qui l'apprend et le sauvegarde) et 13 (qui l'applique sans MCP).

Ce qui doit être IDENTIQUE à l'apprentissage et à l'application est ici, et nulle part ailleurs :
  - la fenêtre : 26 images, 15 avant l'impact et 10 après (impact à l'indice 15) ;
  - la normalisation de chaque squelette (centré sur les hanches, en tailles de tronc, miroir du joueur du haut) ;
  - les entrées du modèle « version B » : les 26 x 17 x 2 = 884 nombres, dans cet ordre.
Le modèle sauvegardé = modele_coups.joblib (la forêt aléatoire) + modele_coups.json (classes, colonnes,
réglages de la normalisation, d'où vient le modèle) : le .json permet de vérifier qu'on l'applique bien.
"""
import json
import warnings

import joblib
import numpy as np

AVANT, APRES = 15, 10                     # fenêtre de 26 images autour de l'impact (comme le 09b)
IMPACT = AVANT                            # indice de l'image de l'impact dans la fenêtre
CONFIANCE_MIN = 0.3                       # articulation moins sûre : traitée comme absente
TRONC_DEFAUT = 50.0                       # échelle par défaut si le tronc n'est pas mesurable (pixels)
NOMS = ['nez', 'oeil G', 'oeil D', 'oreille G', 'oreille D', 'épaule G', 'épaule D', 'coude G', 'coude D',
        'poignet G', 'poignet D', 'hanche G', 'hanche D', 'genou G', 'genou D', 'cheville G', 'cheville D']
COLONNES_B = [f'{NOMS[j]} {"x" if c == 0 else "y"} image {i - IMPACT:+d}'
              for i in range(AVANT + APRES + 1) for j in range(17) for c in range(2)]


def combler(serie):
    """Bouche les trous (NaN) d'une série dans le temps avec les images voisines ; 0 s'il n'y a rien du tout."""
    ok = np.isfinite(serie)
    if not ok.any():
        return np.zeros_like(serie)
    return np.interp(np.arange(len(serie)), np.where(ok)[0], serie[ok])


def normaliser(k, miroir):
    """k (26, 17, 3) -> (26, 17, 2) : centré sur les hanches, en tailles de tronc, miroir si demandé."""
    xy = k[:, :, :2].astype(float).copy()
    xy[~(k[:, :, 2] >= CONFIANCE_MIN)] = np.nan          # articulations peu sûres ou absentes
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # image sans hanches : NaN, comblée juste après
        hanches = np.nanmean(xy[:, [11, 12]], axis=1)   # (26, 2)
        epaules = np.nanmean(xy[:, [5, 6]], axis=1)
        tronc = np.nanmedian(np.linalg.norm(epaules - hanches, axis=1))
    for c in range(2):
        hanches[:, c] = combler(hanches[:, c])
    if not np.isfinite(tronc) or tronc < 5:
        tronc = TRONC_DEFAUT                             # squelette trop incomplet : échelle par défaut
    xy = (xy - hanches[:, None, :]) / tronc
    if miroir:
        xy[:, :, 0] *= -1
    for j in range(17):
        for c in range(2):
            xy[:, j, c] = combler(xy[:, j, c])
    return xy


def miroir(en_haut, gaucher=False):
    """Joueur du HAUT retourné en miroir (il est vu de face) ; un gaucher aussi ; les deux à la fois = pas de miroir.
    Après le miroir, tous les joueurs sont « vus de dos », droitiers."""
    return en_haut != gaucher


def entrees_B(k, en_haut, gaucher=False):
    """Squelette du frappeur sur la fenêtre (26, 17, 3) -> les 884 entrées du modèle (version B)."""
    return normaliser(k, miroir(en_haut, gaucher)).reshape(-1)


def sauver(modele, dossier, infos):
    """modele_coups.joblib (le modèle) + modele_coups.json (classes, colonnes, normalisation, origine)."""
    joblib.dump(modele, dossier / 'modele_coups.joblib')
    description = {'classes': [str(c) for c in modele.classes_], 'colonnes': COLONNES_B,
                   'fenetre': {'avant': AVANT, 'apres': APRES, 'indice_impact': IMPACT},
                   'normalisation': {'centre': 'milieu des hanches', 'echelle': 'taille du tronc (épaules -> hanches)',
                                     'confiance_min': CONFIANCE_MIN, 'tronc_par_defaut_px': TRONC_DEFAUT,
                                     'miroir': 'joueur du haut (vu de face), et gaucher ; les deux = pas de miroir',
                                     'trous': 'comblés avec les images voisines, sinon 0'},
                   **infos}
    (dossier / 'modele_coups.json').write_text(json.dumps(description, ensure_ascii=False, indent=1),
                                               encoding='utf-8')


def charger(dossier):
    """(modèle, description) ; vérifie que les colonnes sont celles de ce fichier (même normalisation)."""
    description = json.loads((dossier / 'modele_coups.json').read_text(encoding='utf-8'))
    if description['colonnes'] != COLONNES_B:
        raise SystemExit('modele_coups.json : colonnes différentes de modele_coups.py -> relancer le script 11')
    return joblib.load(dossier / 'modele_coups.joblib'), description
