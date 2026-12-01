"""ÉTAPE 2 – Télécharger les statistiques du match (Match Charting Project) et les décoder.

Le MCP (la source de Tennis Abstract) décrit chaque point par un code, ex. « 4f2b3* » :
  4  = service extérieur (5 = au corps, 6 = au T)
  f2 = coup droit (f) au milieu (2)       b3 = revers (b) vers le revers (3)
  *  = coup gagnant   (@ = faute directe, # = faute provoquée ; n/w/d/x = filet/large/long/large et long)
Si la 1re balle est faute, la colonne « 2nd » décrit la 2e balle et l'échange.
Ce script transforme chaque point en une liste de coups (qui frappe, quel coup, direction, issue).
Il garde aussi le code brut : par coup (champ « code », ex. « f2 ») et par point (« code_1re », « code_2e »),
puis vérifie que les codes des coups mis bout à bout redonnent bien le code du point.

Les stats ne sont PAS à fournir : le script les télécharge tout seul depuis GitHub, où le Match Charting
Project (Jeff Sackmann, le créateur de Tennis Abstract) publie ses fichiers. Il suffit de connaître
l'identifiant du match (MCP_ID dans commun.py) : c'est la fin de l'adresse de la page Tennis Abstract du
match, ex. tennisabstract.com/charting/20250121-M-Australian_Open-QF-Novak_Djokovic-Carlos_Alcaraz.html

Résultat : resultats/02_points_mcp.json (les 261 points décodés) ; affiche le premier point demandé.
"""
import csv
import io
import json
import urllib.request

from commun import JOUEURS, MCP_CSV, MCP_ID, POINTS, RESULTATS

TYPES = {'f': 'Coup droit', 'b': 'Revers', 'r': 'Slice CD', 's': 'Slice revers', 'v': 'Volée CD', 'z': 'Volée revers',
         'o': 'Smash', 'p': 'Smash revers', 'u': 'Amortie CD', 'y': 'Amortie revers', 'l': 'Lob CD', 'm': 'Lob revers',
         'h': 'Demi-volée CD', 'i': 'Demi-volée revers', 'j': 'Volée frappée CD', 'k': 'Volée frappée revers',
         't': 'Coup spécial', 'q': 'Coup spécial'}
DIR_SERVICE = {'4': 'extérieur', '5': 'au corps', '6': 'au T', '0': ''}
DIR = {'1': 'vers CD', '2': 'milieu', '3': 'vers revers'}
PROF = {'7': 'court', '8': 'mi-profond', '9': 'profond'}
FAUTES = {'n': 'filet', 'w': 'large', 'd': 'long', 'x': 'large et long', '!': 'mal touché', 'e': 'inconnue',
          'g': 'faute de pied', 'V': 'violation de temps'}
AUTRE = {'1': '2', '2': '1'}          # après le joueur 1, c'est le joueur 2 qui frappe, et inversement


def decoder_balle(code, serveur):
    """Code d'UNE balle de service (+ l'échange qui suit) -> (liste de coups, faute de service ?)."""
    c = code.lstrip('c')                           # 'c' = let, ne change rien
    if not c or c[0] in 'SRPQ':                    # points de pénalité : pas de coup
        return [], False
    i = 1 if c[0] in '0456' else 0                 # le 1er chiffre = direction du service
    coups = [{'joueur': serveur, 'type': 'Service', 'direction': DIR_SERVICE.get(c[0], ''),
              'profondeur': '', 'faute': '', 'fin': ''}]
    debuts = [0]                                   # où commence chaque coup dans le code (le service : au début)

    def avec_codes(faute_service):
        """Ajoute à chaque coup son morceau de code MCP brut (de son début jusqu'au début du coup suivant)."""
        for k, cp in enumerate(coups):
            cp['code'] = c[debuts[k]:debuts[k + 1] if k + 1 < len(debuts) else len(c)]
        return coups, faute_service

    while i < len(c) and c[i] == '+':              # '+' = service-volée
        i += 1
    if i < len(c) and c[i] in FAUTES:              # service faute : la balle s'arrête là
        coups[0]['faute'] = FAUTES[c[i]]
        return avec_codes(True)
    if i < len(c) and c[i] in '*#':                # ace ou service gagnant
        coups[0]['fin'] = c[i]
        return avec_codes(False)
    joueur = serveur
    while i < len(c):                              # lecture caractère par caractère
        ch = c[i]
        if ch in TYPES:                            # une lettre = un nouveau coup, frappé par l'autre joueur
            joueur = AUTRE[joueur]
            coups.append({'joueur': joueur, 'type': TYPES[ch], 'direction': '', 'profondeur': '', 'faute': '', 'fin': ''})
            debuts.append(i)                       # ce coup commence sur sa lettre
        elif len(coups) > 1:                       # chiffres et symboles = précisions sur le dernier coup
            cp = coups[-1]
            if ch in DIR: cp['direction'] = DIR[ch]
            elif ch in PROF: cp['profondeur'] = PROF[ch]
            elif ch in 'nwdx!e': cp['faute'] = FAUTES[ch]
            elif ch in '*@#': cp['fin'] = ch
        i += 1
    return avec_codes(False)


# 1) téléchargement du fichier de tous les matchs depuis 2020, on garde les lignes de notre match
print('Téléchargement des statistiques MCP…')
with urllib.request.urlopen(MCP_CSV) as r:
    texte = r.read().decode('utf-8', errors='replace')
lignes = [l for l in csv.DictReader(io.StringIO(texte)) if l['match_id'] == MCP_ID]
print(f'{len(lignes)} points trouvés pour {MCP_ID}')

# 2) décodage de chaque point
points = []
for r in lignes:
    srv = r['Svr']
    c1, faute1 = decoder_balle(r['1st'], srv)
    if r['2nd']:                                   # 1re balle faute : on garde ce geste ET la 2e balle
        for cp in c1: cp['balle'] = '1re (faute)'
        c2, _ = decoder_balle(r['2nd'], srv)
        for cp in c2: cp['balle'] = '2e'
        coups = c1 + c2
    else:
        for cp in c1: cp['balle'] = '1re'
        coups = c1
    for cp in coups:
        cp['nom'] = JOUEURS[cp['joueur']]
    a, b = r['Pts'].split('-')                     # score du jeu, serveur d'abord dans le MCP
    points.append({'point': int(r['Pt']), 'sets_termines': int(r['Set1']) + int(r['Set2']),
                   'jeux': [int(r['Gm1']), int(r['Gm2'])], 'score_serveur': r['Pts'],
                   'pts': [a, b] if srv == '1' else [b, a],          # remis dans l'ordre joueur 1 - joueur 2
                   'serveur': srv, 'gagnant': r['PtWinner'], 'coups': coups,
                   'code_1re': r['1st'], 'code_2e': r['2nd']})       # codes MCP bruts du point

# 3) côté du court -> nombre de changements avant chaque point. On change de côté :
#    - après chaque jeu impair d'un set (le jeu décisif compte pour un jeu : 6-6 puis jeu décisif = 13 jeux, on
#      change donc aussi de côté à la fin d'un set gagné au jeu décisif) ;
#    - PENDANT un jeu décisif, tous les 6 points (après le 6e, le 12e…). Oublié jusqu'ici : le match 1 n'avait pas de
#      jeu décisif ; sur Sinner–Zverev (jeu décisif 7-4 au set 2), tout le set 3 était inversé.
def points_du_jeu_decisif(p):
    """Points déjà joués dans le jeu décisif avant ce point (0 hors jeu décisif ; à 6-6 le score est 0, 1, 2…)."""
    return sum(int(x) for x in p['pts']) if p['jeux'] == [6, 6] else 0


changements_sets_finis, prec = 0, None
for p in points:
    s, g = p['sets_termines'], sum(p['jeux'])
    if prec and s > prec['sets_termines']:          # le point précédent a fini un set
        jeux_du_set = sum(prec['jeux']) + 1
        changements_sets_finis += (jeux_du_set + 1) // 2 + points_du_jeu_decisif(prec) // 6
    prec = p
    p['changements_de_cote'] = changements_sets_finis + (g + 1) // 2 + points_du_jeu_decisif(p) // 6

json.dump(points, open(RESULTATS / '02_points_mcp.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

n_coups = sum(len(p['coups']) for p in points)
print(f'{len(points)} points, {n_coups} coups décodés -> resultats/02_points_mcp.json')

# 4) vérification automatique : pour chaque balle, les codes des coups mis bout à bout doivent redonner
#    le code MCP (sans le 'c' du let ; un point de pénalité S/R/P/Q n'a aucun coup, donc un code vide)
def attendu(code):
    c = code.lstrip('c')
    return '' if not c or c[0] in 'SRPQ' else c

faux = []
for p in points:
    recolle_1re = ''.join(cp['code'] for cp in p['coups'] if cp['balle'] in ('1re', '1re (faute)'))
    recolle_2e = ''.join(cp['code'] for cp in p['coups'] if cp['balle'] == '2e')
    if recolle_1re != attendu(p['code_1re']) or recolle_2e != attendu(p['code_2e']):
        faux.append(p['point'])
print(f'Vérification des codes bruts : {len(points) - len(faux)}/{len(points)} points OK'
      + (f' ; ne collent pas : {faux}' if faux else ''))

# affichage d'un point pour vérifier le décodage (le 1er des POINTS demandés, sinon le point 18)
num = POINTS[0] if POINTS else 18
p = next(p for p in points if p['point'] == num)
print(f"\nPoint {num} : set {p['sets_termines'] + 1}, jeux {p['jeux'][0]}-{p['jeux'][1]}, score {p['score_serveur']}, "
      f"service {JOUEURS[p['serveur']]}, gagné par {JOUEURS[p['gagnant']]} — {len(p['coups'])} coups :")
for k, cp in enumerate(p['coups'], 1):
    print(f"  {k:2d}. {cp['nom']:9s} {cp['type']:14s} {cp['direction']:12s} {cp['balle']:12s} "
          f"code {cp['code']:6s} {cp['faute']}{cp['fin']}")
print(f"  codes MCP du point : 1re = {p['code_1re']!r}, 2e = {p['code_2e']!r}")
