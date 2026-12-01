"""ÉTAPE 13 – Donner un TYPE DE COUP à chaque frappe trouvée sans le MCP (script 12), avec le modèle du script 11.

Le modèle (modele_coups.joblib + .json) a été appris par le 11 sur le match Djokovic–Alcaraz, avec le MCP. Ici on
l'applique TEL QUEL, sans rien réapprendre, à n'importe quel match :
  1. pour chaque frappe du 12 : le squelette du frappeur (son côté : bas ou haut) sur la fenêtre de 26 images
     autour de l'impact (15 avant, 10 après), pris dans les squelettes du 06 ;
  2. la même normalisation qu'à l'apprentissage (modele_coups.py) ; joueur du haut en miroir ;
  3. le modèle donne la classe (Service, Coup droit, Revers, Slice) et sa confiance (probabilité de 0 à 1).
Sans le MCP, on ne sait pas qui est gaucher : tous les joueurs sont traités en DROITIERS (vrai pour les deux
matchs du projet ; à revoir pour un gaucher).
ATTENTION : sur le match Djokovic–Alcaraz, le modèle a appris sur ces mêmes frappes : le type de coup y est
OPTIMISTE. Le vrai test est un match qu'il n'a jamais vu (Sinner–Zverev).

Modèle utilisé : resultats/<match par défaut>/11_classification/ (Djokovic–Alcaraz), ou le dossier donné par la
variable d'environnement PAM_MODELE.
Résultat : resultats/<match>/sans_mcp/13_coups_auto.csv (les frappes du 12 + type prédit, confiance, images sans
           squelette dans la fenêtre)
"""
import csv
import os
from pathlib import Path

import numpy as np

import modele_coups
from commun import ICI, MATCH_PAR_DEFAUT, numero_image, RESULTATS_SANS_MCP, squelettes_des_passages
from modele_coups import APRES, AVANT, entrees_B

DOSSIER_MODELE = Path(os.environ.get('PAM_MODELE', ICI / 'resultats' / MATCH_PAR_DEFAUT / '11_classification'))
modele, description = modele_coups.charger(DOSSIER_MODELE)
print(f"modèle : {DOSSIER_MODELE} (appris sur {description['appris_sur']['match']}, "
      f"{description['appris_sur']['frappes']} frappes ; classes {', '.join(description['classes'])})")

frappes = list(csv.DictReader(open(RESULTATS_SANS_MCP / '12_frappes_auto.csv', encoding='utf-8-sig'), delimiter=';'))
besoin = {int(f['passage']) for f in frappes}
squelettes = {p['passage']: (numero_image(t), kp) for p, t, kp in squelettes_des_passages() if p['passage'] in besoin}

X, manquantes = [], []
for f in frappes:
    images, kp = squelettes[int(f['passage'])]
    c = 1 if f['cote'] == 'haut' else 0
    n = int(f['image_impact_num'])
    fenetre = np.full((AVANT + APRES + 1, 17, 3), np.nan, np.float32)        # NaN = pas de squelette
    for j, num in enumerate(range(n - AVANT, n + APRES + 1)):
        i = np.where(images == num)[0]
        if len(i):
            fenetre[j] = kp[i[0], c]
    manquantes.append(int((~np.isfinite(fenetre[:, 0, 0])).sum()))
    X.append(entrees_B(fenetre, en_haut=c == 1))
X = np.array(X)
proba = modele.predict_proba(X)
for f, pr, m in zip(frappes, proba, manquantes):
    f['type_predit'] = str(modele.classes_[int(np.argmax(pr))])
    f['confiance_0a1'] = round(float(pr.max()), 2)
    f['images_squelette_manquantes_nb'] = m

with open(RESULTATS_SANS_MCP / '13_coups_auto.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=list(frappes[0]), delimiter=';')
    w.writeheader()
    w.writerows(frappes)
compte = {c: sum(f['type_predit'] == c for f in frappes) for c in modele.classes_}
print(f"{len(frappes)} frappes -> {', '.join(f'{c} {n}' for c, n in compte.items())}")
print(f'-> {RESULTATS_SANS_MCP}/13_coups_auto.csv')
