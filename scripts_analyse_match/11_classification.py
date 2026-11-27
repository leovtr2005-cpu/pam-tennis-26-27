"""ÉTAPE 11 – Reconnaître le type de coup à partir du squelette (forêt aléatoire).

Données : le dataset du script 09b (annotations.csv + keypoints.npz : 26 images, impact à l'indice 15).
Classes : Service, Coup droit, Revers, Slice (la classe « Autre », un mélange de 11 coups rares, est mise de
côté dans l'essai principal ; un essai à 5 classes la reprend).

1. Normalisation de chaque squelette, image par image :
   - centré sur le milieu des hanches (on ne garde que la FORME du corps, pas sa position sur le court) ;
   - divisé par la taille du tronc (épaules -> hanches) : joueur du fond et joueur du bas à la même échelle ;
   - joueur du HAUT retourné en miroir (x -> -x) : il est vu de face, son coup droit part à gauche de l'image ;
     après le miroir, tous les joueurs sont « vus de dos » (un gaucher serait aussi retourné, voir MAINS) ;
   - articulations peu sûres (confiance < 0,3) ou absentes : comblées avec les images voisines, sinon 0.
2. Deux versions des entrées : A = squelette à l'impact seul (34 nombres) ; B = fenêtre de 26 images (884).
3. Forêt aléatoire (300 arbres, classes équilibrées) et validation croisée PAR POINT (StratifiedGroupKFold,
   5 morceaux) : les frappes d'un même point ne sont jamais à la fois dans l'apprentissage et dans le test.
4. Comparaison à une base naïve (toujours la classe la plus fréquente de l'apprentissage).
Essais : A et B (4 classes) ; B sans les frappes a_verifier ; B à 5 classes ; B appris sur un joueur et testé
sur l'autre ; détail des erreurs des slices (slice CD / slice revers).

Résultat : resultats/11_classification/ : rapport.txt, matrice_confusion.png (essai principal : B, 4 classes),
           predictions.csv (une ligne par frappe : vraie classe, classe prédite, point, a_verifier)
"""
import csv
import warnings

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from commun import JOUEURS, MAINS, RESULTATS

GRAINE = 0
CLASSES_4 = ['Service', 'Coup droit', 'Revers', 'Slice']
CLASSES_5 = CLASSES_4 + ['Autre']
IMPACT = 15                               # indice de l'image de l'impact dans la fenêtre de 26 images
NOMS = ['nez', 'oeil G', 'oeil D', 'oreille G', 'oreille D', 'épaule G', 'épaule D', 'coude G', 'coude D',
        'poignet G', 'poignet D', 'hanche G', 'hanche D', 'genou G', 'genou D', 'cheville G', 'cheville D']

DATASET = RESULTATS / '09b_dataset_complet'
sortie = RESULTATS / '11_classification'
sortie.mkdir(exist_ok=True)
rapport = []


def ecrire(txt=''):
    print(txt)
    rapport.append(txt)


# ------------------------------------------------------------------ 1) les données
ann = list(csv.DictReader(open(DATASET / 'annotations.csv', encoding='utf-8-sig'), delimiter=';'))
det = {r['id']: r for r in csv.DictReader(open(DATASET / 'details_techniques.csv', encoding='utf-8-sig'), delimiter=';')}
kp = np.load(DATASET / 'keypoints.npz')
assert list(kp['ids']) == [a['id'] for a in ann], 'keypoints.npz et annotations.csv pas dans le même ordre'
K = kp['keypoints']                                     # (frappes, 26 images, 17 articulations, [x, y, confiance])


# ------------------------------------------------------------------ 2) normalisation
def combler(serie):
    """Bouche les trous (NaN) d'une série dans le temps avec les images voisines ; 0 s'il n'y a rien du tout."""
    ok = np.isfinite(serie)
    if not ok.any():
        return np.zeros_like(serie)
    return np.interp(np.arange(len(serie)), np.where(ok)[0], serie[ok])


def normaliser(k, miroir):
    """k (26, 17, 3) -> (26, 17, 2) : centré sur les hanches, en tailles de tronc, miroir si demandé."""
    xy = k[:, :, :2].astype(float).copy()
    xy[~(k[:, :, 2] >= 0.3)] = np.nan                   # articulations peu sûres ou absentes
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # image sans hanches : NaN, comblée juste après
        hanches = np.nanmean(xy[:, [11, 12]], axis=1)   # (26, 2)
        epaules = np.nanmean(xy[:, [5, 6]], axis=1)
        tronc = np.nanmedian(np.linalg.norm(epaules - hanches, axis=1))
    for c in range(2):
        hanches[:, c] = combler(hanches[:, c])
    if not np.isfinite(tronc) or tronc < 5:
        tronc = 50.0                                     # squelette trop incomplet : échelle par défaut
    xy = (xy - hanches[:, None, :]) / tronc
    if miroir:
        xy[:, :, 0] *= -1
    for j in range(17):
        for c in range(2):
            xy[:, j, c] = combler(xy[:, j, c])
    return xy


# miroir : joueur du haut (vu de face), et gaucher ; les deux à la fois = pas de miroir
miroirs = [(det[a['id']]['cote_image'] == 'haut') != (MAINS[a['joueur']] == 'gaucher') for a in ann]
XY = np.array([normaliser(k, m) for k, m in zip(K, miroirs)])          # (frappes, 26, 17, 2)
X_A = XY[:, IMPACT].reshape(len(ann), -1)                               # version A : 34 nombres
X_B = XY.reshape(len(ann), -1)                                          # version B : 884 nombres
noms_B = [f'{NOMS[j]} {"x" if c == 0 else "y"} image {i - IMPACT:+d}' for i in range(26) for j in range(17) for c in range(2)]
y_tout = np.array([a['classe'] for a in ann])
points = np.array([int(a['point']) for a in ann])
joueurs = np.array([a['joueur'] for a in ann])
a_verif = np.array([a['a_verifier'] == 'oui' for a in ann])
types = np.array([a['type_coup'] for a in ann])


def foret():
    return RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=GRAINE, n_jobs=-1)


# ------------------------------------------------------------------ 3) validation croisée par point
def validation(X, y, groupes):
    """5 morceaux, par point. -> (prédictions hors morceau du modèle, de la base naïve, scores par morceau)."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    pred, naif = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
    scores = []
    for app, test in cv.split(X, y, groupes):
        pred[test] = foret().fit(X[app], y[app]).predict(X[test])
        naif[test] = DummyClassifier(strategy='most_frequent').fit(X[app], y[app]).predict(X[test])
        scores.append(((pred[test] == y[test]).mean(), balanced_accuracy_score(y[test], pred[test])))
    return pred, naif, np.array(scores)


def bilan(nom, y, pred, naif, scores=None):
    s = '' if scores is None else (f" (par morceau : {scores[:, 0].mean():.1%} ± {scores[:, 0].std():.1%})")
    ecrire(f'{nom} : {len(y)} frappes')
    ecrire(f'  modèle     : exactitude {(pred == y).mean():.1%}{s} · exactitude équilibrée '
           f'{balanced_accuracy_score(y, pred):.1%}')
    ecrire(f'  base naïve : exactitude {(naif == y).mean():.1%} · exactitude équilibrée '
           f'{balanced_accuracy_score(y, naif):.1%}  (toujours « {max(set(naif), key=list(naif).count)} »)')


ecrire('ÉTAPE 11 – classification du type de coup (forêt aléatoire, validation croisée par point)')
ecrire(f'{len(ann)} frappes dans le dataset, {len(set(points))} points')
ecrire()

# essais A et B, 4 classes
m4 = np.isin(y_tout, CLASSES_4)
ecrire(f'--- 4 classes ({", ".join(f"{c} {(y_tout == c).sum()}" for c in CLASSES_4)})')
pA, nA, sA = validation(X_A[m4], y_tout[m4], points[m4])
bilan('Version A : squelette à l impact seul (34 nombres)', y_tout[m4], pA, nA, sA)
pB, nB, sB = validation(X_B[m4], y_tout[m4], points[m4])
bilan('Version B : fenêtre de 26 images (884 nombres)', y_tout[m4], pB, nB, sB)
ecrire()

# essai principal (B, 4 classes) : détail par classe et matrice de confusion
ecrire('--- Essai principal : version B, 4 classes')
ecrire(classification_report(y_tout[m4], pB, labels=CLASSES_4, digits=3, zero_division=0))
mc = confusion_matrix(y_tout[m4], pB, labels=CLASSES_4)
ecrire('Matrice de confusion (lignes = vraie classe, colonnes = classe prédite) :')
ecrire(' ' * 12 + ''.join(f'{c[:10]:>11s}' for c in CLASSES_4))
for c, ligne in zip(CLASSES_4, mc):
    ecrire(f'{c:12s}' + ''.join(f'{v:11d}' for v in ligne))
ecrire()

# erreurs des slices : slice CD et slice revers séparément
ecrire('--- Slices : où vont-ils ? (version B, 4 classes)')
ts, ps = types[m4], pB
for t in ('Slice CD', 'Slice revers'):
    m = ts == t
    if m.any():
        ecrire(f'  {t:13s} ({m.sum():3d}) : ' + ' · '.join(f'{c} {(ps[m] == c).sum()}' for c in CLASSES_4))
ecrire()

# les entrées qui comptent le plus (modèle appris sur toutes les frappes, 4 classes, version B)
imp = foret().fit(X_B[m4], y_tout[m4]).feature_importances_
ecrire('--- Les 10 entrées les plus utiles au modèle (version B)')
for k in np.argsort(imp)[::-1][:10]:
    ecrire(f'  {noms_B[k]:32s} {imp[k]:.4f}')
par_art = {NOMS[j]: imp.reshape(26, 17, 2)[:, j].sum() for j in range(17)}
ecrire('  par articulation (somme sur les 26 images et x/y) : '
       + ', '.join(f'{n} {v:.2f}' for n, v in sorted(par_art.items(), key=lambda kv: -kv[1])[:6]))
ecrire()

# essai sans les frappes a_verifier
m = m4 & ~a_verif
ecrire(f'--- Sans les frappes a_verifier ({a_verif[m4].sum()} retirées)')
p, n_, s = validation(X_B[m], y_tout[m], points[m])
bilan('Version B, 4 classes', y_tout[m], p, n_, s)
ecrire()

# essai à 5 classes
m5 = np.isin(y_tout, CLASSES_5)
ecrire(f'--- 5 classes (avec « Autre » : {(y_tout == "Autre").sum()} frappes)')
p5, n5, s5 = validation(X_B[m5], y_tout[m5], points[m5])
bilan('Version B, 5 classes', y_tout[m5], p5, n5, s5)
ecrire(classification_report(y_tout[m5], p5, labels=CLASSES_5, digits=3, zero_division=0))

# un joueur -> l'autre
ecrire('--- Appris sur un joueur, testé sur l autre (version B, 4 classes)')
J1, J2 = JOUEURS['1'], JOUEURS['2']                     # les deux joueurs du match (commun.py)
for appris, teste in ((J1, J2), (J2, J1)):
    ma, mt = m4 & (joueurs == appris), m4 & (joueurs == teste)
    p = foret().fit(X_B[ma], y_tout[ma]).predict(X_B[mt])
    n_ = DummyClassifier(strategy='most_frequent').fit(X_B[ma], y_tout[ma]).predict(X_B[mt])
    bilan(f'Appris sur {appris} ({ma.sum()}), testé sur {teste}', y_tout[mt], p, n_)
ecrire()

# ------------------------------------------------------------------ 4) fichiers de résultats
with open(sortie / 'predictions.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh, delimiter=';')
    w.writerow(['id', 'point', 'joueur', 'type_coup', 'classe_vraie', 'classe_predite', 'correct', 'a_verifier'])
    for a, p in zip([a for a, m in zip(ann, m4) if m], pB):
        w.writerow([a['id'], a['point'], a['joueur'], a['type_coup'], a['classe'], p,
                    'oui' if p == a['classe'] else 'non', a['a_verifier']])
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    pct = mc / mc.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(CLASSES_4)):
        for j in range(len(CLASSES_4)):
            ax.text(j, i, f'{mc[i, j]}\n{pct[i, j]:.0%}', ha='center', va='center',
                    color='white' if pct[i, j] > 0.5 else 'black', fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES_4)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES_4)
    ax.set_xlabel('classe prédite'); ax.set_ylabel('vraie classe')
    ax.set_title(f'Forêt aléatoire, fenêtre de 26 images, validation par point\n'
                 f'exactitude {(pB == y_tout[m4]).mean():.1%} (base naïve {(nB == y_tout[m4]).mean():.1%})')
    fig.tight_layout(); fig.savefig(sortie / 'matrice_confusion.png', dpi=120)
except ImportError:
    ecrire('(matplotlib absent : pas de matrice_confusion.png)')
(sortie / 'rapport.txt').write_text('\n'.join(rapport) + '\n', encoding='utf-8')
print(f'\n-> {sortie} (rapport.txt, matrice_confusion.png, predictions.csv)')
