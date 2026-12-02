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
5. Frappes à DÉFAUT VISIBLE exclues par défaut, de l'apprentissage ET de l'évaluation (EXCLURE_PAR_DEFAUT) : les
   7 raisons du contrôle de qualité du 09b qui disent que le squelette ou l'image n'est pas exploitable (voir
   EXCLURE). Elles restent dans le dataset, signalées ; une ligne du rapport donne le score SANS cette exclusion.
Un seul découpage peut s'écarter de plusieurs points (surtout pour les slices) : les chiffres officiels sont la
moyenne ± écart-type sur 10 graines, calculée par controles/stabilite_11.py avec les fonctions de ce script.

Résultat : resultats/11_classification/ : rapport.txt, matrice_confusion.png (essai principal : B, 4 classes),
           predictions.csv (une ligne par frappe : vraie classe, classe prédite, point, a_verifier),
           modele_coups.joblib + modele_coups.json : le modèle FINAL (version B, 4 classes, appris sur toutes les
           frappes gardées), appliqué sans MCP par le script 13. La normalisation est dans modele_coups.py.
"""
import csv

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from commun import JOUEURS, MAINS, MATCH, RESULTATS
import modele_coups                       # normalisation et sauvegarde du modèle (communes avec le script 13)
from modele_coups import IMPACT, miroir, NOMS, normaliser

GRAINE = 0
CLASSES_4 = ['Service', 'Coup droit', 'Revers', 'Slice']
CLASSES_5 = CLASSES_4 + ['Autre']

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


# ------------------------------------------------------------------ 2) normalisation (modele_coups.py)
# miroir : joueur du haut (vu de face), et gaucher ; les deux à la fois = pas de miroir
miroirs = [miroir(det[a['id']]['cote_image'] == 'haut', MAINS[a['joueur']] == 'gaucher') for a in ann]
XY = np.array([normaliser(k, m) for k, m in zip(K, miroirs)])          # (frappes, 26, 17, 2)
X_A = XY[:, IMPACT].reshape(len(ann), -1)                               # version A : 34 nombres
X_B = XY.reshape(len(ann), -1)                                          # version B : 884 nombres
noms_B = [f'{NOMS[j]} {"x" if c == 0 else "y"} image {i - IMPACT:+d}' for i in range(26) for j in range(17) for c in range(2)]
y_tout = np.array([a['classe'] for a in ann])
points = np.array([int(a['point']) for a in ann])
joueurs = np.array([a['joueur'] for a in ann])
a_verif = np.array([a['a_verifier'] == 'oui' for a in ann])
types = np.array([a['type_coup'] for a in ann])

# frappes à DÉFAUT VISIBLE (contrôle de qualité du 09b) : squelette qui n'est pas celui du frappeur (arbitre,
# spectateur), image qui n'est pas celle de la caméra principale, ou squelette absent / incomplet. Apprendre dessus =
# apprendre du bruit : elles sont exclues de l'apprentissage ET de l'évaluation, mais restent dans le dataset
# (a_verifier). Jusqu'au 2 décembre 2026 : les 2 premières raisons seulement (23 frappes) ; retours de l'encadrant :
# les 7 (52 frappes après le recalage des temps du 06). Chaque texte est cherché DANS raison_a_verifier.
EXCLURE = ("image de l'impact sur un autre plan",          # image de l'impact filmée par une autre caméra
           'squelette sur une autre personne',             # le cadre du frappeur saute sur quelqu'un d'autre
           'changement de plan dans la fenêtre du clip',   # la caméra change pendant les 26 images
           "pas de squelette à l'impact",
           "squelette incomplet à l'impact",
           'images sans squelette sur 26',                 # 10 images ou plus sans squelette sur 26
           'gros plan')                                    # joueur trop grand : pas la caméra principale
EXCLURE_PAR_DEFAUT = True
faux = np.array([any(r in a['raison_a_verifier'] for r in EXCLURE) for a in ann])
exclues = faux if EXCLURE_PAR_DEFAUT else np.zeros(len(ann), dtype=bool)
m4 = np.isin(y_tout, CLASSES_4)                         # les 4 classes de l'essai principal
J1, J2 = JOUEURS['1'], JOUEURS['2']                     # les deux joueurs du match (commun.py)


def foret(graine=GRAINE):
    return RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=graine, n_jobs=-1)


# ------------------------------------------------------------------ 3) validation croisée par point
def validation(X, y, groupes, exclu, graine=GRAINE):
    """5 morceaux, par point, découpés sur les frappes GARDÉES (exclu = False).
    -> (prédictions hors morceau du modèle, de la base naïve, scores par morceau sur les frappes gardées).
    Les frappes exclues n'apprennent jamais et ne comptent pas dans les scores ; elles sont quand même prédites, par
    le modèle du morceau qui teste leur point (il n'a donc jamais vu leur point), pour predictions.csv."""
    garde = np.where(~exclu)[0]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=graine)
    pred, naif = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
    scores = []
    for app, test in cv.split(X[garde], y[garde], groupes[garde]):
        app, test = garde[app], garde[test]
        a_predire = np.union1d(test, np.where(exclu & np.isin(groupes, groupes[test]))[0])
        modele = foret(graine).fit(X[app], y[app])
        pred[a_predire] = modele.predict(X[a_predire])
        naif[a_predire] = DummyClassifier(strategy='most_frequent').fit(X[app], y[app]).predict(X[a_predire])
        scores.append(((pred[test] == y[test]).mean(), balanced_accuracy_score(y[test], pred[test])))
    reste = np.array([p is None for p in pred])         # exclues dont le point n'a aucune frappe gardée
    if reste.any():
        pred[reste] = foret(graine).fit(X[garde], y[garde]).predict(X[reste])
        naif[reste] = DummyClassifier(strategy='most_frequent').fit(X[garde], y[garde]).predict(X[reste])
    return pred, naif, np.array(scores)


def croise(appris, teste, exclu, graine=GRAINE):
    """Appris sur un joueur, testé sur l'autre (version B, 4 classes, frappes gardées).
    -> (nb de frappes apprises, vraies classes testées, prédictions, base naïve)."""
    ma, mt = m4 & ~exclu & (joueurs == appris), m4 & ~exclu & (joueurs == teste)
    p = foret(graine).fit(X_B[ma], y_tout[ma]).predict(X_B[mt])
    n_ = DummyClassifier(strategy='most_frequent').fit(X_B[ma], y_tout[ma]).predict(X_B[mt])
    return ma.sum(), y_tout[mt], p, n_


def scores_principaux(graine, exclu):
    """Les chiffres du README pour UNE graine (de 0 à 1) : versions A et B (exactitude, exactitude équilibrée,
    rappel du slice) et essais croisés. Utilisée par controles/stabilite_11.py (10 graines)."""
    r, k = {}, ~exclu[m4]
    for v, X in (('A', X_A), ('B', X_B)):
        p = validation(X[m4], y_tout[m4], points[m4], exclu[m4], graine)[0][k]
        y = y_tout[m4][k]
        r[f'{v} exactitude'] = (p == y).mean()
        r[f'{v} exactitude équilibrée'] = balanced_accuracy_score(y, p)
        r[f'{v} rappel du slice'] = ((p == 'Slice') & (y == 'Slice')).sum() / (y == 'Slice').sum()
    for a, t in ((J1, J2), (J2, J1)):
        _, y, p, _ = croise(a, t, exclu, graine)
        r[f'{a} -> {t} exactitude'] = (p == y).mean()
        r[f'{a} -> {t} exactitude équilibrée'] = balanced_accuracy_score(y, p)
    return r


def bilan(nom, y, pred, naif, scores=None):
    s = '' if scores is None else (f" (par morceau : {scores[:, 0].mean():.1%} ± {scores[:, 0].std():.1%})")
    ecrire(f'{nom} : {len(y)} frappes')
    ecrire(f'  modèle     : exactitude {(pred == y).mean():.1%}{s} · exactitude équilibrée '
           f'{balanced_accuracy_score(y, pred):.1%}')
    ecrire(f'  base naïve : exactitude {(naif == y).mean():.1%} · exactitude équilibrée '
           f'{balanced_accuracy_score(y, naif):.1%}  (toujours « {max(set(naif), key=list(naif).count)} »)')


# ====== fin des définitions : controles/stabilite_11.py exécute ce script JUSQU'ICI, puis appelle
#        scores_principaux() avec 10 graines. Ci-dessous : les essais du rapport (graine GRAINE).

ecrire('ÉTAPE 11 – classification du type de coup (forêt aléatoire, validation croisée par point)')
ecrire(f'{len(ann)} frappes dans le dataset, {len(set(points))} points')
ecrire(f'{exclues.sum()} frappes à défaut visible exclues (apprentissage et évaluation) : ' + ' ; '.join(EXCLURE)
       + ' ; elles restent dans le dataset, signalées'
       if EXCLURE_PAR_DEFAUT else f'Frappes à défaut visible NON exclues (EXCLURE_PAR_DEFAUT = False) : {faux.sum()}')
ecrire(f'Graine {GRAINE} (un seul découpage) ; moyenne ± écart-type sur 10 graines : stabilite.txt '
       f'(controles/stabilite_11.py)')
ecrire()

# essais A et B, 4 classes (g4 : frappes gardées parmi les 4 classes)
g4 = ~exclues[m4]
ecrire(f'--- 4 classes ({", ".join(f"{c} {(y_tout[m4 & ~exclues] == c).sum()}" for c in CLASSES_4)})')
pA, nA, sA = validation(X_A[m4], y_tout[m4], points[m4], exclues[m4])
bilan('Version A : squelette à l impact seul (34 nombres)', y_tout[m4][g4], pA[g4], nA[g4], sA)
pB, nB, sB = validation(X_B[m4], y_tout[m4], points[m4], exclues[m4])
bilan('Version B : fenêtre de 26 images (884 nombres)', y_tout[m4][g4], pB[g4], nB[g4], sB)
p0, n0, s0 = validation(X_B[m4], y_tout[m4], points[m4], np.zeros(m4.sum(), dtype=bool))
bilan('Pour comparaison, version B SANS exclure les frappes à défaut visible', y_tout[m4], p0, n0, s0)
ecrire()

# essai principal (B, 4 classes) : détail par classe et matrice de confusion
ecrire('--- Essai principal : version B, 4 classes')
ecrire(classification_report(y_tout[m4][g4], pB[g4], labels=CLASSES_4, digits=3, zero_division=0))
mc = confusion_matrix(y_tout[m4][g4], pB[g4], labels=CLASSES_4)
ecrire('Matrice de confusion (lignes = vraie classe, colonnes = classe prédite) :')
ecrire(' ' * 12 + ''.join(f'{c[:10]:>11s}' for c in CLASSES_4))
for c, ligne in zip(CLASSES_4, mc):
    ecrire(f'{c:12s}' + ''.join(f'{v:11d}' for v in ligne))
ecrire()

# erreurs des slices : slice CD et slice revers séparément
ecrire('--- Slices : où vont-ils ? (version B, 4 classes)')
ts, ps = types[m4][g4], pB[g4]
for t in ('Slice CD', 'Slice revers'):
    m = ts == t
    if m.any():
        ecrire(f'  {t:13s} ({m.sum():3d}) : ' + ' · '.join(f'{c} {(ps[m] == c).sum()}' for c in CLASSES_4))
ecrire()

# les entrées qui comptent le plus (modèle appris sur toutes les frappes, 4 classes, version B)
imp = foret().fit(X_B[m4 & ~exclues], y_tout[m4 & ~exclues]).feature_importances_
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
p, n_, s = validation(X_B[m], y_tout[m], points[m], exclues[m])
bilan('Version B, 4 classes', y_tout[m][~exclues[m]], p[~exclues[m]], n_[~exclues[m]], s)
ecrire()

# essai à 5 classes
m5 = np.isin(y_tout, CLASSES_5)
ecrire(f'--- 5 classes (avec « Autre » : {(y_tout == "Autre").sum()} frappes)')
p5, n5, s5 = validation(X_B[m5], y_tout[m5], points[m5], exclues[m5])
k5 = ~exclues[m5]
bilan('Version B, 5 classes', y_tout[m5][k5], p5[k5], n5[k5], s5)
ecrire(classification_report(y_tout[m5][k5], p5[k5], labels=CLASSES_5, digits=3, zero_division=0))

# un joueur -> l'autre
ecrire('--- Appris sur un joueur, testé sur l autre (version B, 4 classes)')
for appris, teste in ((J1, J2), (J2, J1)):
    n_app, y, p, n_ = croise(appris, teste, exclues)
    bilan(f'Appris sur {appris} ({n_app}), testé sur {teste}', y, p, n_)
ecrire()

# ------------------------------------------------------------------ 4) fichiers de résultats
with open(sortie / 'predictions.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh, delimiter=';')
    w.writerow(['id', 'point', 'joueur', 'type_coup', 'classe_vraie', 'classe_predite', 'correct', 'a_verifier',
                'exclue_squelette_faux'])
    for a, p, ex in zip([a for a, m in zip(ann, m4) if m], pB, exclues[m4]):
        w.writerow([a['id'], a['point'], a['joueur'], a['type_coup'], a['classe'], p,
                    'oui' if p == a['classe'] else 'non', a['a_verifier'], 'oui' if ex else 'non'])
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
                 f'exactitude {(pB[g4] == y_tout[m4][g4]).mean():.1%} (base naïve {(nB[g4] == y_tout[m4][g4]).mean():.1%})')
    fig.tight_layout(); fig.savefig(sortie / 'matrice_confusion.png', dpi=120)
except ImportError:
    ecrire('(matplotlib absent : pas de matrice_confusion.png)')
(sortie / 'rapport.txt').write_text('\n'.join(rapport) + '\n', encoding='utf-8')

# ------------------------------------------------------------------ 5) le modèle FINAL, pour le script 13 (sans MCP)
# version B, 4 classes, appris sur TOUTES les frappes gardées (sans les squelettes faux), graine GRAINE
g = m4 & ~exclues
final = foret().fit(X_B[g], y_tout[g])
modele_coups.sauver(final, sortie, {
    'appris_sur': {'match': MATCH, 'frappes': int(g.sum()), 'points': int(len(set(points[g]))),
                   'par_classe': {c: int((y_tout[g] == c).sum()) for c in CLASSES_4},
                   'exclues': 'frappes à défaut visible (' + ' ; '.join(EXCLURE) + ')'},
    'modele': f'forêt aléatoire, 300 arbres, classes équilibrées, graine {GRAINE}',
    'score_validation_croisee': 'voir stabilite.txt (moyenne ± écart-type sur 10 graines)'})
print(f'modèle final sauvegardé : {g.sum()} frappes -> modele_coups.joblib + modele_coups.json')
print(f'\n-> {sortie} (rapport.txt, matrice_confusion.png, predictions.csv, modele_coups.joblib/.json)')
