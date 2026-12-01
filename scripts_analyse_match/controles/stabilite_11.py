"""CONTRÔLE de stabilité du script 11 : les chiffres officiels de la classification (README).

Un seul découpage de la validation croisée peut s'écarter de plusieurs points du « vrai » score, surtout pour les
slices (environ 80 frappes) : sur le match 1, le rappel du slice valait 50,6 % avec la graine 0 et 49,3 % ± 2,7 en
moyenne sur 10 graines. On relance donc la classification avec 10 graines (0 à 9 : découpage par point ET forêt
aléatoire) et on donne la moyenne ± l'écart-type.

Pas de copie du code du 11 : ce script EXÉCUTE 11_classification.py jusqu'à la ligne « fin des définitions »
(mêmes données, même normalisation, même forêt, même exclusion des frappes à squelette faux), puis appelle sa
fonction scores_principaux() pour chaque graine, avec et sans l'exclusion.

Utilisation (depuis le dossier scripts_analyse_match, venv activé, APRÈS le 11) :
  python3 controles/stabilite_11.py
Durée : quelques minutes. Résultat : tableau à l'écran + resultats/<match>/11_classification/stabilite.txt
"""
import sys
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parents[1]                # dossier scripts_analyse_match
sys.path.insert(0, str(ICI))                             # pour trouver commun.py
GRAINES = range(10)

# les définitions du 11 (données, normalisation, validation, scores_principaux), sans ses essais
source = (ICI / '11_classification.py').read_text(encoding='utf-8')
fin = source.index('# ====== fin des définitions')
onze = {'__name__': 'onze'}
exec(compile(source[:fin], '11_classification.py', 'exec'), onze)

lignes = []


def ecrire(txt=''):
    print(txt)
    lignes.append(txt)


versions = {'avec exclusion (officiel)': onze['exclues'],
            'sans exclusion (comparaison)': np.zeros(len(onze['ann']), dtype=bool)}
resultats = {}
for nom, exclu in versions.items():
    par_graine = [onze['scores_principaux'](g, exclu) for g in GRAINES]
    resultats[nom] = {c: (100 * np.mean([r[c] for r in par_graine]), 100 * np.std([r[c] for r in par_graine]))
                      for c in par_graine[0]}
    resultats[nom]['frappes'] = int((onze['m4'] & ~exclu).sum())
    print(f'{nom} : fait')

ecrire('STABILITÉ du script 11 : moyenne ± écart-type sur 10 graines (0 à 9 : découpage par point et forêt)')
ecrire(f"{len(onze['ann'])} frappes dans le dataset ; {onze['faux'].sum()} à squelette faux (exclues dans la version "
       f"officielle : « image de l impact sur un autre plan » ou « squelette sur une autre personne »)")
ecrire()
noms = list(resultats)
ecrire(f"{'':44s}" + ''.join(f'{n:>30s}' for n in noms))
ecrire(f"{'frappes (4 classes)':44s}" + ''.join(f"{resultats[n]['frappes']:>30d}" for n in noms))
for c in [c for c in resultats[noms[0]] if c != 'frappes']:
    ecrire(f'{c:44s}' + ''.join(f"{resultats[n][c][0]:>23.1f} % ± {resultats[n][c][1]:.1f}" for n in noms))
sortie = onze['sortie'] / 'stabilite.txt'
sortie.write_text('\n'.join(lignes) + '\n', encoding='utf-8')
print(f'\n-> {sortie}')
