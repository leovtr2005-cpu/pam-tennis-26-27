"""CONTRÔLE du recalage des temps du 06 (controles/recaler_temps_06.py) : les squelettes sont-ils sur la bonne image ?

Méthode : on relance YOLO pose (le même modèle que le 06) sur les 26 images d'un clip (lues comme le 09b), et on
cherche le décalage d (en images, de -3 à +3) pour lequel les squelettes ENREGISTRÉS collent le mieux aux squelettes
recalculés (erreur moyenne des articulations / taille du joueur). Squelettes à la bonne image -> d = 0.
Tirages (graine 2026) :
  - match 1 (dataset) : les 30 clips non signalés du diagnostic du 2 décembre 2026 (passages des deux sortes), 10 clips
    de passages en X,5 s (jamais touchés par le recalage), et frappe_001_01 / frappe_001_02 (passage 0, de -15 à +15) ;
  - match 2 (frappes du mode sans MCP, 12_frappes_auto.csv) : 30 frappes de passages recalés, 10 de passages en X,5 s.
Un clip sans assez d'images avec squelette est remplacé par le suivant du tirage.
ATTENTION : le tirage du match 1 se fait dans le dataset du moment (frappes non signalées). Après une nouvelle chaîne
07 -> 09b, ce ne sont plus exactement les mêmes 30 clips (le contrôle reste valable : on attend toujours d = 0).
Résultat du 2 décembre 2026, après recalage : match 1 -> 0 sur les 30, les 10 et les 2 ; match 2 -> 29 à 0 et 1 à +1
(passage_121_03 : erreurs presque égales à 0 et +1, joueur presque immobile), et 0 sur les 10.

Utilisation (depuis scripts_analyse_match, venv activé ; 5 à 10 min par match) :
  PAM_MATCH=ao2025_qf_djokovic_alcaraz python3 controles/verif_recalage.py resultats/verif_recalage_m1.json
  PAM_MATCH=ao2025_f_sinner_zverev     python3 controles/verif_recalage.py resultats/verif_recalage_m2.json
"""
import csv, json, random, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # pour trouver commun.py
from ultralytics import YOLO
from commun import (RESULTATS, RESULTATS_COMMUN, RESULTATS_SANS_MCP, FPS, MATCH, PAR_PASSAGE, Video, numero_image,
                    squelettes_du_point, fichier_squelettes)
pose = YOLO('yolo11s-pose.pt'); video = Video()
P03 = json.load(open(RESULTATS_COMMUN/'03_passages.json')); P03 = P03['passages'] if isinstance(P03, dict) else P03
recale = lambda debut: round(((debut - 0.5) * FPS) % 1, 6) != 0 or debut < 0.5
cand = []                                  # (id, n_imp, cote, chargeur de squelettes, passage recalé ?)
if PAR_PASSAGE:                            # match 2 : frappes du mode sans MCP
    deb = {p['passage']: p['debut'] for p in P03}
    for r in csv.DictReader(open(RESULTATS_SANS_MCP/'12_frappes_auto.csv', encoding='utf-8-sig'), delimiter=';'):
        p = int(r['passage'])
        cand.append((f"passage_{p:03d}_{int(r['rang']):02d}", int(r['image_impact_num']), 0 if r['cote'] == 'bas' else 1,
                     ('passage', p), recale(deb[p])))
else:                                      # match 1 : frappes non signalées du dataset
    D = RESULTATS/'09b_dataset_complet'
    A = {r['id']: r for r in csv.DictReader(open(D/'annotations.csv', encoding='utf-8-sig'), delimiter=';')}
    T = {r['id']: r for r in csv.DictReader(open(D/'details_techniques.csv', encoding='utf-8-sig'), delimiter=';')}
    P04 = json.load(open(RESULTATS/'04_passages_points.json'))
    ok = sorted(i for i, r in A.items() if r['a_verifier'] == 'non')
    random.seed(2026); trente = random.sample(ok, 30)          # les MÊMES 30 clips que le diagnostic
    for i in ok + ['frappe_001_01', 'frappe_001_02']:
        n = int(T[i]['image_impact_num']); num = int(A[i]['point'])
        pp = [p for p in P04 if p['point'] == num and p['debut'] - 0.5 <= n / FPS <= p['fin'] + 0.3]
        cand.append((i, n, 0 if T[i]['cote_image'] == 'bas' else 1, ('point', num), recale(pp[0]['debut'])))
cache = {}
def fenetre(src, c, n0, n1):
    if src not in cache:
        if src[0] == 'passage':
            d = np.load(fichier_squelettes(passage=src[1])); cache[src] = (d['t'], d['kp'])
        else:
            t, kp, _ = squelettes_du_point(src[1], P04); cache[src] = (t, kp)
    t, kp = cache[src]; par = {m: i for i, m in enumerate(numero_image(t))}
    W = np.full((n1 - n0 + 1, 17, 3), np.nan, np.float32)
    for j, m in enumerate(range(n0, n1 + 1)):
        if m in par: W[j] = kp[par[m], c]
    return W
def kp_yolo(img, k):
    v = k[k[:, 2] > 0.3]
    if len(v) < 6: return None
    x0, y0, x1, y1 = v[:,0].min(), v[:,1].min(), v[:,0].max(), v[:,1].max(); bw, bh = x1-x0, y1-y0
    X1 = int(max(0, x0-0.6*bw)); X2 = int(min(1920, x1+0.6*bw)); Y1 = int(max(0, y0-0.4*bh)); Y2 = int(min(1080, y1+0.3*bh))
    cr = img[Y1:Y2, X1:X2]; s = max(1.0, 320/max(1, cr.shape[0]))
    r = pose(cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), imgsz=320, conf=0.1, verbose=False)[0]
    if r.keypoints is None or len(r.keypoints) == 0: return None
    bx = r.boxes.xyxy.cpu().numpy()
    q = r.keypoints.data.cpu().numpy()[int(np.argmax((bx[:,2]-bx[:,0])*(bx[:,3]-bx[:,1])))].copy()
    q[:,0] = q[:,0]/s + X1; q[:,1] = q[:,1]/s + Y1
    return q
def mesure(ident, n, c, src, M=3):
    W = fenetre(src, c, n - 15 - M, n + 10 + M)
    t0 = (n - 15) / FPS
    imgs = [im for _, im in video.lire(t0, t0 + 26 / FPS)][:26]
    err = {d: [] for d in range(-M, M + 1)}
    for j, im in enumerate(imgs):
        ref = W[j + M]
        if not np.isfinite(ref[0, 0]): continue
        q = kp_yolo(im, ref)
        if q is None: continue
        h = max(1.0, np.nanmax(ref[:, 1]) - np.nanmin(ref[:, 1]))
        for d in err:
            r2 = W[j + M + d]; m = (q[:, 2] > 0.3) & (r2[:, 2] > 0.3)
            if np.isfinite(r2[0, 0]) and m.sum() >= 6:
                err[d].append(np.linalg.norm(q[m, :2] - r2[m, :2], axis=1).mean() / h)
    moy = {d: float(np.mean(v)) if len(v) >= 5 else np.nan for d, v in err.items()}
    if not np.isfinite(moy[0]): return None, moy
    return min((d for d in moy if np.isfinite(moy[d])), key=lambda d: moy[d]), moy
random.seed(2026)
if PAR_PASSAGE:
    groupes = {'recalés': random.sample([x for x in cand if x[4]], 45), 'X,5 s (non touchés)': random.sample([x for x in cand if not x[4]], 20)}
    voulus = {'recalés': 30, 'X,5 s (non touchés)': 10}
else:
    par_id = {x[0]: x for x in cand}
    autres = [x for x in cand if not x[4] and x[0] not in trente and not x[0].startswith('frappe_001')]
    random.seed(2026)
    groupes = {'30 clips du diagnostic': [par_id[i] for i in trente], 'X,5 s (non touchés)': random.sample(autres, 15),
               'point 1 (passage 0)': [par_id['frappe_001_01'], par_id['frappe_001_02']]}
    voulus = {'30 clips du diagnostic': 30, 'X,5 s (non touchés)': 10, 'point 1 (passage 0)': 2}
res = {}
for g, liste in groupes.items():
    ds = []
    for x in liste:
        if len(ds) == voulus[g]: break
        d, moy = mesure(*x[:4], M=15 if g.startswith('point 1') else 3)
        if d is None: continue                       # pas assez d images avec squelette : clip suivant du tirage
        ds.append(d)
        print(f'  [{g}] {x[0]} : décalage {d:+d} (erreur à 0 : {moy[0]:.3f}, à +1 : {moy.get(1, np.nan):.3f}, à -1 : {moy.get(-1, np.nan):.3f})', flush=True)
    ds = np.array(ds); res[g] = ds.tolist()
    print(f'{MATCH} — {g} : {len(ds)} clips, décalage moyen {ds.mean():+.2f} image, répartition '
          f'{ {int(v): int((ds == v).sum()) for v in sorted(set(ds))} }', flush=True)
json.dump(res, open(sys.argv[1], 'w'))
