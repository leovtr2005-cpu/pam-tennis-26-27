"""ÉTAPE 14 – Que vaut le mode SANS MCP ? Comparaison des frappes et des coups trouvés sans le MCP (scripts 12 et
13) avec la référence AVEC le MCP.

Ce script est le SEUL du mode sans MCP qui lit le MCP : il sert de corrigé, rien d'autre.
Référence :
  - les points du MCP (02) retrouvés dans la vidéo (04) ; pour chacun, la suite de ses coups dans le MCP ;
  - si le match a un dataset (09b, match Djokovic–Alcaraz) : les points du dataset seulement, et leurs frappes
    placées dans le temps (09b, et 07 pour toutes les frappes de ces points).
Qui est de quel côté ? Sans le MCP, le 12 donne le CÔTÉ (bas / haut) de chaque frappe, pas le nom. Pour comparer,
on fait comme le 07 : chaque point dont le 12 a trouvé le service « vote » pour le côté de départ du joueur 1
(serveur du MCP + changements de côté), puis on suit les changements de côté du MCP.
Indicateurs :
  - par FRAPPE (seulement s'il y a un dataset, donc des instants de référence) : frappes du dataset retrouvées
    (même côté, à ±TOLERANCE s) ; fausses frappes = frappes trouvées qui ne correspondent à aucune frappe du 07 ;
    type de coup juste parmi les frappes retrouvées ;
  - par POINT : bon NOMBRE de coups ; bon nombre ET bon JOUEUR à chaque coup (ordre des côtés) ; bon nombre, bon
    joueur ET bon TYPE à chaque coup (4 classes : un coup « Autre » du MCP est forcément faux), « de bout en bout » ;
  - par COUP, dans les points au bon nombre de coups : bon joueur, bon type (coup par coup, dans l'ordre) ;
  - par COUP, dans TOUS les points : les coups trouvés sont alignés sur ceux du MCP dans l'ordre du point
    (programmation dynamique, trous permis, même côté) ; type juste parmi les coups alignés.
On donne aussi les chiffres du seul point 18 (celui qui a servi à régler les seuils du 12) s'il est dans la liste.

Résultat : resultats/<match>/sans_mcp/14_comparaison.txt (+ 14_comparaison.json, 14_points.csv : un point par ligne)
"""
import csv
import json

import numpy as np

from commun import BASE_RESULTATS, JOUEURS, MATCH, REGLAGE, RESULTATS_SANS_MCP

TOLERANCE = 0.12                 # même côté, à ±0,12 s (3 images) : la frappe est retrouvée
POINT_DE_REGLAGE = 18            # le point qui a servi à régler les seuils du 12 (match Djokovic–Alcaraz)
avec_mcp = BASE_RESULTATS / 'avec_mcp' if REGLAGE.get('SOUS_DOSSIERS') else BASE_RESULTATS
dataset = avec_mcp / '09b_dataset_complet'


def classe(type_coup):
    """Type du MCP -> 5 classes (comme le 09b) ; le modèle n'en connaît que 4 (pas « Autre »)."""
    if type_coup in ('Service', 'Coup droit', 'Revers'):
        return type_coup
    return 'Slice' if type_coup.startswith('Slice') else 'Autre'


def lire(chemin):
    return list(csv.DictReader(open(chemin, encoding='utf-8-sig'), delimiter=';'))


points_mcp = {p['point']: p for p in json.load(open(avec_mcp / '02_points_mcp.json', encoding='utf-8'))}
passages_04 = json.load(open(avec_mcp / '04_passages_points.json'))
coups = lire(RESULTATS_SANS_MCP / '13_coups_auto.csv')
for c in coups:
    c['t'] = float(c['t_impact_s'])
bilan_12 = json.loads((RESULTATS_SANS_MCP / '12_bilan.json').read_text(encoding='utf-8'))

# ------------------------------------------------------------------ les points de référence et leurs coups trouvés
a_un_dataset = (dataset / 'annotations.csv').exists()
if a_un_dataset:
    ann = lire(dataset / 'annotations.csv')
    det = {r['id']: r for r in lire(dataset / 'details_techniques.csv')}
    nums = sorted({int(a['point']) for a in ann})
    origine = f'les {len(nums)} points du dataset (09b)'
else:
    nums = sorted({p['point'] for p in passages_04 if p['point']})
    origine = f'les {len(nums)} points du MCP retrouvés dans la vidéo (04)'
passages_du_point = {n: {p['passage'] for p in passages_04 if p['point'] == n} for n in nums}
auto = {n: sorted((c for c in coups if int(c['passage']) in passages_du_point[n]), key=lambda c: c['t']) for n in nums}

# côté de départ du joueur 1 : vote des points dont le 1er coup trouvé est un service (comme le 07)
votes = []
for n in nums:
    if auto[n] and auto[n][0]['service'] == 'oui':
        j1_en_bas = (auto[n][0]['cote'] == 'bas') == (points_mcp[n]['serveur'] == '1')
        votes.append(j1_en_bas != (points_mcp[n]['changements_de_cote'] % 2 == 1))
j1_en_bas_depart = bool(np.mean(votes) > 0.5)
accord_vote = max(np.mean(votes), 1 - np.mean(votes))


def cote_attendu(n, joueur):
    """Côté (bas / haut) du joueur '1' ou '2' du MCP au point n."""
    j1_en_bas = j1_en_bas_depart != (points_mcp[n]['changements_de_cote'] % 2 == 1)
    return 'bas' if (joueur == '1') == j1_en_bas else 'haut'


# ------------------------------------------------------------------ indicateurs par point (et par coup)
def aligner(ref, trouve):
    """Aligne dans l'ORDRE les coups du MCP et les coups trouvés, en autorisant les trous (coup manqué ou en trop) :
    programmation dynamique, +1 si les deux coups sont du même côté, -1 sinon ou pour un trou. Renvoie les paires
    (coup du MCP, coup trouvé) alignées et du MÊME côté."""
    n, m = len(ref), len(trouve)
    S = np.zeros((n + 1, m + 1)); S[:, 0] = -np.arange(n + 1); S[0, :] = -np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i, j] = max(S[i - 1, j - 1] + (1 if ref[i - 1][0] == trouve[j - 1][0] else -1), S[i - 1, j] - 1, S[i, j - 1] - 1)
    paires, i, j = [], n, m
    while i > 0 and j > 0:
        if S[i, j] == S[i - 1, j - 1] + (1 if ref[i - 1][0] == trouve[j - 1][0] else -1):
            if ref[i - 1][0] == trouve[j - 1][0]:
                paires.append((ref[i - 1], trouve[j - 1]))
            i, j = i - 1, j - 1
        elif S[i, j] == S[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return paires


par_point = []
for n in nums:
    ref = [(cote_attendu(n, cp['joueur']), classe(cp['type'])) for cp in points_mcp[n]['coups']]
    trouve = [(c['cote'], c['type_predit']) for c in auto[n]]
    nb = len(ref) == len(trouve)
    joueurs = nb and all(r[0] == a[0] for r, a in zip(ref, trouve))
    types = joueurs and all(r[1] == a[1] for r, a in zip(ref, trouve))
    par_point.append({'point': n, 'coups_mcp': len(ref), 'coups_trouves': len(trouve), 'bon_nombre': nb,
                      'bon_joueur': joueurs, 'bon_type': types,
                      'coups_bon_joueur': sum(r[0] == a[0] for r, a in zip(ref, trouve)) if nb else None,
                      'coups_bon_type': sum(r[1] == a[1] for r, a in zip(ref, trouve)) if nb else None,
                      'coups_mcp_4_classes': sum(r[1] != 'Autre' for r in ref),
                      'alignes': len(al := aligner(ref, trouve)),
                      'alignes_4_classes': sum(r[1] != 'Autre' for r, _ in al),
                      'alignes_bon_type': sum(r[1] == a[1] for r, a in al),
                      'avec_autre': any(r[1] == 'Autre' for r in ref)})


# ------------------------------------------------------------------ indicateurs par frappe (s'il y a un dataset)
def apparier(trouvees, refs):
    """Paires (trouvée, référence) de même côté à ±TOLERANCE s, les plus proches d'abord, une fois chacune."""
    paires = sorted((abs(a['t'] - r['t']), ia, ir) for ia, a in enumerate(trouvees) for ir, r in enumerate(refs)
                    if a['cote'] == r['cote'] and abs(a['t'] - r['t']) <= TOLERANCE)
    prises_a, prises_r, res = set(), set(), {}
    for _, ia, ir in paires:
        if ia not in prises_a and ir not in prises_r:
            prises_a.add(ia); prises_r.add(ir); res[ia] = ir
    return res


def par_frappe(sel):
    if not a_un_dataset:
        return None
    refs = [{'t': float(a['t_impact_s']), 'cote': det[a['id']]['cote_image'], 'classe': a['classe']}
            for a in ann if int(a['point']) in sel]
    f07 = [{'t': float(r['t_impact_s']), 'cote': 'haut' if r['cote'] == '1' else 'bas', 'point': int(r['point'])}
           for r in lire(avec_mcp / '07_frappes.csv') if int(r['point']) in sel]
    trouvees = [c for n in sel for c in auto[n]]
    ok = apparier(trouvees, refs)
    vs07 = apparier(trouvees, f07)
    justes_4 = [(trouvees[ia]['type_predit'], refs[ir]['classe']) for ia, ir in ok.items() if refs[ir]['classe'] != 'Autre']
    # où sont les fausses frappes ? (par rapport aux frappes du 07 du même point)
    ou = {'avant le 1er coup': 0, 'après le dernier coup': 0, 'décalée (même côté, à moins de 0,5 s)': 0,
          'au milieu de l échange, loin de tout coup': 0}
    for ia, a in enumerate(trouvees):
        if ia in vs07:
            continue
        n = next(n for n in sel if a in auto[n])
        r_pt = sorted(r['t'] for r in f07 if r['point'] == n)
        proche = min((abs(a['t'] - r['t']) for r in f07 if r['point'] == n and r['cote'] == a['cote']), default=99)
        if r_pt and a['t'] < r_pt[0] - 0.3:
            ou['avant le 1er coup'] += 1
        elif r_pt and a['t'] > r_pt[-1] + 0.3:
            ou['après le dernier coup'] += 1
        elif proche <= 0.5:
            ou['décalée (même côté, à moins de 0,5 s)'] += 1
        else:
            ou['au milieu de l échange, loin de tout coup'] += 1
    return {'frappes_reference': len(refs), 'frappes_trouvees': len(trouvees), 'retrouvees': len(ok),
            'fausses': len(trouvees) - len(vs07), 'fausses_ou': ou, 'retrouvees_4_classes': len(justes_4),
            'type_juste': sum(a == b for a, b in justes_4)}


def resume(sel):
    pp = [x for x in par_point if x['point'] in sel]
    nb = [x for x in pp if x['bon_nombre']]
    return {'points': len(pp), 'coups_mcp': sum(x['coups_mcp'] for x in pp),
            'coups_trouves': sum(x['coups_trouves'] for x in pp), 'bon_nombre': len(nb),
            'bon_joueur': sum(x['bon_joueur'] for x in pp), 'bon_type': sum(x['bon_type'] for x in pp),
            'points_sans_autre': sum(not x['avec_autre'] for x in pp),
            'bon_type_sans_autre': sum(x['bon_type'] for x in pp if not x['avec_autre']),
            'coups_des_points_bon_nombre': sum(x['coups_mcp'] for x in nb),
            'coups_bon_joueur': sum(x['coups_bon_joueur'] for x in nb), 'coups_bon_type': sum(x['coups_bon_type'] for x in nb),
            'coups_mcp_4_classes': sum(x['coups_mcp_4_classes'] for x in pp), 'alignes': sum(x['alignes'] for x in pp),
            'alignes_4_classes': sum(x['alignes_4_classes'] for x in pp),
            'alignes_bon_type': sum(x['alignes_bon_type'] for x in pp),
            'frappes': par_frappe(sel)}


groupes = {'tous': resume(nums)}
if POINT_DE_REGLAGE in nums and MATCH == 'ao2025_qf_djokovic_alcaraz':
    groupes[f'point {POINT_DE_REGLAGE} (réglage)'] = resume([POINT_DE_REGLAGE])
    groupes[f'sans le point {POINT_DE_REGLAGE}'] = resume([n for n in nums if n != POINT_DE_REGLAGE])
hors = sum(1 for c in coups if not any(int(c['passage']) in passages_du_point[n] for n in nums))

# ------------------------------------------------------------------ rapport
lignes = []


def ecrire(txt=''):
    print(txt)
    lignes.append(txt)


def pc(a, b):
    return f'{a}/{b} ({a / b:.1%})' if b else '—'


ecrire(f'ÉTAPE 14 – mode SANS MCP comparé au MCP : {MATCH}')
ecrire(f'Référence : {origine}. Joueur 1 ({JOUEURS["1"]}) en bas au début du match : {j1_en_bas_depart} '
       f'(vote de {len(votes)} points, accord {accord_vote:.0%}).')
ecrire(f"Script 12 : {bilan_12['frappes']} frappes sur {bilan_12['passages']} passages ; {hors} frappes dans des passages "
       f"hors de ces points (non comptées).")
ecrire(f"Filtre « endroit possible du court » : {bilan_12['images_endroit_impossible']} images sur "
       f"{bilan_12['images_camera']} de la caméra principale ({bilan_12['images_endroit_impossible'] / max(1, bilan_12['images_camera']):.1%}) ; "
       f"{bilan_12['pics_rejetes']} pics de frappe rejetés.")
ecrire()
for nom, r in groupes.items():
    ecrire(f'--- {nom} : {r["points"]} points, {r["coups_mcp"]} coups au MCP, {r["coups_trouves"]} coups trouvés')
    f = r['frappes']
    if f:
        ecrire(f"  frappes du dataset retrouvées (même côté, ±{TOLERANCE} s) : {pc(f['retrouvees'], f['frappes_reference'])}")
        ecrire(f"  fausses frappes (aucune frappe du 07 à ±{TOLERANCE} s)    : {pc(f['fausses'], f['frappes_trouvees'])}")
        ecrire('      dont : ' + ' ; '.join(f'{k} {v}' for k, v in f['fausses_ou'].items()))
        ecrire(f"  type de coup juste parmi les retrouvées (4 classes)     : {pc(f['type_juste'], f['retrouvees_4_classes'])}")
    ecrire(f"  points au bon nombre de coups                           : {pc(r['bon_nombre'], r['points'])}")
    ecrire(f"  ... et le bon joueur à chaque coup                      : {pc(r['bon_joueur'], r['points'])}")
    ecrire(f"  ... et le bon type à chaque coup (de bout en bout)      : {pc(r['bon_type'], r['points'])}"
           f"   [points sans coup « Autre » : {pc(r['bon_type_sans_autre'], r['points_sans_autre'])}]")
    ecrire(f"  coups des points au bon nombre : bon joueur {pc(r['coups_bon_joueur'], r['coups_des_points_bon_nombre'])}, "
           f"bon type {pc(r['coups_bon_type'], r['coups_des_points_bon_nombre'])}")
    ecrire(f"  TOUS les coups, alignés dans l'ordre du point (même côté) : {pc(r['alignes'], r['coups_mcp'])} des coups du MCP ; "
           f"bon type {pc(r['alignes_bon_type'], r['alignes_4_classes'])} des alignés (4 classes), soit "
           f"{pc(r['alignes_bon_type'], r['coups_mcp_4_classes'])} de tous les coups du MCP (4 classes)")
    ecrire()

RESULTATS_SANS_MCP.mkdir(parents=True, exist_ok=True)
(RESULTATS_SANS_MCP / '14_comparaison.txt').write_text('\n'.join(lignes) + '\n', encoding='utf-8')
(RESULTATS_SANS_MCP / '14_comparaison.json').write_text(json.dumps(
    {'match': MATCH, 'reference': origine, 'j1_en_bas_depart': j1_en_bas_depart, 'vote': [len(votes), accord_vote],
     'bilan_12': bilan_12, 'hors_points': hors, 'groupes': groupes}, ensure_ascii=False, indent=1), encoding='utf-8')
with open(RESULTATS_SANS_MCP / '14_points.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(par_point[0]), delimiter=';')
    w.writeheader()
    w.writerows(par_point)
print(f'-> {RESULTATS_SANS_MCP}/14_comparaison.txt, 14_comparaison.json, 14_points.csv')
