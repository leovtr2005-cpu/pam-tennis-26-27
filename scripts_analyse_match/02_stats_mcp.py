"""ÉTAPE 2 – Télécharger les statistiques du match (Match Charting Project) et les décoder.

Le MCP (la source de Tennis Abstract) décrit chaque point par un code, ex. « 4f2b3* » :
  4  = service extérieur (5 = au corps, 6 = au T)
  f2 = coup droit (f) au milieu (2)       b3 = revers (b) vers le revers (3)
  *  = coup gagnant   (@ = faute directe, # = faute provoquée ; n/w/d/x = filet/large/long/large et long)
Si la 1re balle est faute, la colonne « 2nd » décrit la 2e balle et l'échange.
Ce script transforme chaque point en une liste de coups (qui frappe, quel coup, direction, issue).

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
    while i < len(c) and c[i] == '+':              # '+' = service-volée
        i += 1
    if i < len(c) and c[i] in FAUTES:              # service faute : la balle s'arrête là
        coups[0]['faute'] = FAUTES[c[i]]
        return coups, True
    if i < len(c) and c[i] in '*#':                # ace ou service gagnant
        coups[0]['fin'] = c[i]
        return coups, False
    joueur = serveur
    while i < len(c):                              # lecture caractère par caractère
        ch = c[i]
        if ch in TYPES:                            # une lettre = un nouveau coup, frappé par l'autre joueur
            joueur = AUTRE[joueur]
            coups.append({'joueur': joueur, 'type': TYPES[ch], 'direction': '', 'profondeur': '', 'faute': '', 'fin': ''})
        elif len(coups) > 1:                       # chiffres et symboles = précisions sur le dernier coup
            cp = coups[-1]
            if ch in DIR: cp['direction'] = DIR[ch]
            elif ch in PROF: cp['profondeur'] = PROF[ch]
            elif ch in 'nwdx!e': cp['faute'] = FAUTES[ch]
            elif ch in '*@#': cp['fin'] = ch
        i += 1
    return coups, False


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
                   'serveur': srv, 'gagnant': r['PtWinner'], 'coups': coups})

# 3) côté du court : on change de côté après chaque jeu impair d'un set -> nombre de changements avant chaque point
jeux_sets_finis, prec = [], None
for p in points:
    s, g = p['sets_termines'], sum(p['jeux'])
    if prec and s > prec[0]:
        jeux_sets_finis.append(prec[1] + 1)
    prec = (s, g)
    p['changements_de_cote'] = sum((x + 1) // 2 for x in jeux_sets_finis) + (g + 1) // 2

json.dump(points, open(RESULTATS / '02_points_mcp.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

n_coups = sum(len(p['coups']) for p in points)
print(f'{len(points)} points, {n_coups} coups décodés -> resultats/02_points_mcp.json')

# affichage d'un point pour vérifier le décodage (le 1er des POINTS demandés, sinon le point 18)
num = POINTS[0] if POINTS else 18
p = next(p for p in points if p['point'] == num)
print(f"\nPoint {num} : set {p['sets_termines'] + 1}, jeux {p['jeux'][0]}-{p['jeux'][1]}, score {p['score_serveur']}, "
      f"service {JOUEURS[p['serveur']]}, gagné par {JOUEURS[p['gagnant']]} — {len(p['coups'])} coups :")
for k, cp in enumerate(p['coups'], 1):
    print(f"  {k:2d}. {cp['nom']:9s} {cp['type']:14s} {cp['direction']:12s} {cp['balle']:12s} {cp['faute']}{cp['fin']}")
