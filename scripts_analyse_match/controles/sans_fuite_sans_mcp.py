"""CONTRÔLE : comparaison AVEC / SANS MCP sur le MÊME match, SANS FUITE d'information (lecture seule).

L'ancienne mesure du mode sans MCP (12 -> 13 -> 14) avait deux fuites :
  a) TYPE DE COUP : le modèle du 11 a appris sur toutes les frappes du match, donc aussi sur le point qu'il prédit.
     Ici : chaque frappe trouvée est prédite par le modèle du PLI de validation croisée du 11 qui n'a PAS vu son point
     (mêmes plis que le 11 : StratifiedGroupKFold par point, 5 plis, mêmes frappes exclues) ; graines 0 à 9.
  b) PÉNALITÉ du 12 (PENALITE_FRAPPE) : réglée sur tous les points, puis mesurée sur les mêmes. Ici : points coupés en
     deux moitiés au hasard (graine 2026). Règle de réglage : le plus de points au bon nombre de coups sans perdre de
     frappes retrouvées (grille 0 à 1,5). Choisie sur A -> appliquée à B ; choisie sur B -> appliquée à A.
Réutilise les fonctions du 11 (jusqu'à « # ====== fin des définitions »), du 12 (jusqu'à la détection) et du 14
(jusqu'au résumé) : aucun seuil n'est recopié ici.

À lancer APRÈS 11, 12, 13 et 14 (le 13_coups_auto.csv donne l'« ancienne mesure »), depuis scripts_analyse_match :
  python3 controles/sans_fuite_sans_mcp.py            (environ 2 min)
Résultat : resultats/<match>/sans_mcp/sans_fuite.json
  ancien                 : mesure du 14 (avec les deux fuites)
  sans_fuite             : sans aucune fuite (moyenne, écart-type sur 10 graines)
  ancien_type_sans_fuite : détections de l'ancienne mesure + type sans fuite (part de la fuite du type seule)
"""
import copy, csv, json, os, random, sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
os.chdir(Path(__file__).resolve().parents[1])                     # dossier scripts_analyse_match
sys.path.insert(0, '.')                                            # pour trouver commun.py et modele_coups.py
from commun import RESULTATS_SANS_MCP
T0 = time.time()
def charger(fichier, marque, extra=None):
    src = open(fichier, encoding='utf-8').read(); src = src[:src.index(marque)]
    g = {'__name__': 'x'}; g.update(extra or {}); exec(compile(src, fichier, 'exec'), g); return g
g11 = charger('11_classification.py', '# ====== fin des définitions')
g12 = charger('12_frappes_sans_mcp.py', '# ------------------------------------------------------------------ détection, passage par passage')
from commun import numero_image, squelettes_des_passages
from modele_coups import entrees_B, AVANT, APRES
# 1) candidats et squelettes de chaque passage (code actuel du 12)
P = []
for p, t, kp in squelettes_des_passages():
    if len(t) < 5: continue
    brut, sig, imp, _ = g12['signaux'](t, kp, p)
    cand, t_dep = [], t[0]
    serv = g12['trouver_service'](t, kp)
    if serv:
        _, j, c = serv
        cand.append({'passage': p['passage'], 't': float(t[j]), 'cote': c, 'score': float(sig[c][j]), 'service': True, 'deuxieme': False}); t_dep = t[j]
        s2 = g12['trouver_2e_service'](t, kp, j, c)
        if s2: cand.append({'passage': p['passage'], 't': float(t[s2[1]]), 'cote': c, 'score': float(sig[c][s2[1]]), 'service': True, 'deuxieme': True})
    for c in (0, 1):
        pk, _ = g12['find_peaks'](sig[c], height=g12['SEUIL_PIC'], distance=int(round(g12['ECART_MIN'] * g12['FPS'])))
        cand += [{'passage': p['passage'], 't': float(t[i]), 'cote': c, 'score': float(sig[c][i]), 'service': False, 'deuxieme': False} for i in pk if t[i] > t_dep]
    cand.sort(key=lambda f: f['t'])
    P.append({'passage': p['passage'], 'cand': cand, 'images': numero_image(t), 'kp': kp})
print(f'candidats : {len(P)} passages ({time.time() - T0:.0f} s)', flush=True)
def detections(pen_par_passage):
    out = []
    for q in P:
        g12['PENALITE_FRAPPE'] = pen_par_passage(q['passage'])
        for f in g12['nettoyer'](copy.deepcopy(q['cand'])):
            out.append({'passage': str(q['passage']), 't_impact_s': str(f['t']), 'cote': 'haut' if f['cote'] == 1 else 'bas',
                        'service': 'oui' if f['service'] else 'non', 'type_predit': 'Coup droit'})
    return out
# 2) l'évaluation du 14, sur des détections et des points donnés
src14 = open('14_comparer_sans_mcp.py', encoding='utf-8').read()
src14 = src14[:src14.index("groupes = {'tous'")].replace("coups = lire(RESULTATS_SANS_MCP / '13_coups_auto.csv')", "coups = COUPS")
def evaluer(coups, sel=None):
    g = {'__name__': 'x', 'COUPS': copy.deepcopy(coups)}; exec(compile(src14, '14', 'exec'), g)
    return g['resume'](sel if sel is not None else g['nums']), g['nums'], g['passages_du_point']
_, NUMS, PAS_PT = evaluer(detections(lambda p: 1.0))
point_du_passage = {p: n for n, ps in PAS_PT.items() for p in ps}
# 3) pénalité sans fuite : moitiés A / B (graine 2026), règle d'hier sur une moitié, mesure sur l'autre
random.seed(2026); A = set(random.sample(NUMS, len(NUMS) // 2)); B = set(NUMS) - A
GRILLE = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.2, 1.25, 1.5]
def choisir(moitie):
    res = {pen: evaluer(detections(lambda p, pen=pen: pen), sorted(moitie))[0] for pen in GRILLE}
    ref = res[0.0]['frappes']['retrouvees']
    ok = [pen for pen in GRILLE if res[pen]['frappes']['retrouvees'] >= ref]
    choix = max(ok, key=lambda pen: (res[pen]['bon_nombre'], -pen))
    return choix, {pen: (res[pen]['frappes']['retrouvees'], res[pen]['bon_nombre']) for pen in GRILLE}
pen_A, detail_A = choisir(A); pen_B, detail_B = choisir(B)
print(f'pénalité choisie sur A : {pen_A} ; sur B : {pen_B} ({time.time() - T0:.0f} s)', flush=True)
moitie = {n: ('A' if n in A else 'B') for n in NUMS}
det_sf = detections(lambda p: pen_A if moitie.get(point_du_passage.get(p)) == 'B' else pen_B)   # B mesuré avec le choix de A, A avec celui de B
det_old = detections(lambda p: 1.0)
# 4) type de coup sans fuite : modèle du pli qui n'a pas vu le point (mêmes plis que le 11, 10 graines)
def entrees(d):
    q = next(q for q in P if q['passage'] == int(d['passage']))
    c = 1 if d['cote'] == 'haut' else 0; n = int(numero_image(float(d['t_impact_s'])))
    w = np.full((AVANT + APRES + 1, 17, 3), np.nan, np.float32)
    for j, num in enumerate(range(n - AVANT, n + APRES + 1)):
        i = np.where(q['images'] == num)[0]
        if len(i): w[j] = q['kp'][i[0], c]
    return entrees_B(w, en_haut=c == 1)
def types_sans_fuite(dets, graine):
    X_B, y, pts, ex, m4 = g11['X_B'], g11['y_tout'], g11['points'], g11['exclues'], g11['m4']
    garde = np.where(m4 & ~ex)[0]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=graine)
    Xd = np.array([entrees(d) for d in dets]); ptd = np.array([point_du_passage.get(int(d['passage']), -1) for d in dets])
    pred = np.array(['Coup droit'] * len(dets), dtype=object); fait = np.zeros(len(dets), bool)
    for app, test in cv.split(X_B[garde], y[garde], pts[garde]):
        app, test = garde[app], garde[test]
        sel = np.isin(ptd, pts[test])
        if sel.any():
            pred[sel] = g11['foret'](graine).fit(X_B[app], y[app]).predict(Xd[sel]); fait |= sel
    reste = ~fait & np.isin(ptd, NUMS)                          # points sans frappe gardée : jamais vus par aucun modèle
    if reste.any():
        pred[reste] = g11['foret'](graine).fit(X_B[garde], y[garde]).predict(Xd[reste])
    out = copy.deepcopy(dets)
    for d, t in zip(out, pred): d['type_predit'] = str(t)
    return out
def mesures(r):
    f = r['frappes']
    return {'retrouvees': f['retrouvees'] / f['frappes_reference'], 'fausses': f['fausses'] / f['frappes_trouvees'],
            'bon_nombre': r['bon_nombre'] / r['points'], 'bon_joueur': r['bon_joueur'] / r['points'],
            'type_retrouvees': f['type_juste'] / f['retrouvees_4_classes'], 'type_tous': r['alignes_bon_type'] / r['coups_mcp_4_classes'],
            'trouvees': f['frappes_trouvees']}
ancien = list(csv.DictReader(open(RESULTATS_SANS_MCP / '13_coups_auto.csv', encoding='utf-8-sig'), delimiter=';'))
M_ancien = mesures(evaluer(ancien)[0])
L_sf, L_old_sf = [], []
for gr in range(10):
    L_sf.append(mesures(evaluer(types_sans_fuite(det_sf, gr))[0]))
    L_old_sf.append(mesures(evaluer(types_sans_fuite(det_old, gr))[0]))
    print(f'graine {gr} faite ({time.time() - T0:.0f} s)', flush=True)
moy = lambda L, k: (100 * np.mean([x[k] for x in L]), 100 * np.std([x[k] for x in L]))
res = {'pen_A': pen_A, 'pen_B': pen_B, 'detail_A': detail_A, 'detail_B': detail_B, 'nA': len(A), 'nB': len(B),
       'ancien': M_ancien, 'sans_fuite': {k: moy(L_sf, k) for k in L_sf[0]}, 'ancien_type_sans_fuite': {k: moy(L_old_sf, k) for k in L_old_sf[0]}}
res["sans_fuite"]["trouvees"] = [x / 100 for x in res["sans_fuite"]["trouvees"]]   # moy() multiplie par 100 (pourcentages)
res["ancien_type_sans_fuite"]["trouvees"] = [x / 100 for x in res["ancien_type_sans_fuite"]["trouvees"]]
json.dump(res, open(RESULTATS_SANS_MCP / 'sans_fuite.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
