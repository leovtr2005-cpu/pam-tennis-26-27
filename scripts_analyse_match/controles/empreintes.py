"""CONTRÔLE « rien n'a bougé » : empreintes (sha256, 16 premiers caractères) des 17 résultats clés d'un match.

À quoi ça sert : avant et après une modification qui ne doit PAS changer les résultats d'un match (rangement,
refactorisation, travail sur un autre match), on compare les empreintes à une référence. Une seule ligne qui
diffère = quelque chose a changé : on s'arrête et on cherche pourquoi.
  - les .npz sont comparés sur leur CONTENU (les tableaux), pas sur le fichier zip ;
  - annotations.xlsx est comparé sur ses VALEURS (le fichier contient sa date d'écriture) ;
  - les squelettes du 06 donnent une seule empreinte pour tout le dossier.
Le match est choisi par PAM_MATCH, comme pour les autres scripts (par défaut : Djokovic–Alcaraz).

Utilisation (depuis le dossier scripts_analyse_match, venv activé) :
  python3 controles/empreintes.py                        -> affiche les empreintes
  python3 controles/empreintes.py --ecrire  FICHIER.txt  -> écrit une NOUVELLE référence (ex. après un changement voulu)
  python3 controles/empreintes.py --comparer FICHIER.txt -> compare à une référence : code de sortie 0 si tout est
                                                            identique, 1 sinon (les lignes qui diffèrent sont affichées)
Référence actuelle du match Djokovic–Alcaraz : resultats/ao2025_qf_djokovic_alcaraz/empreintes_apres_exclusion_11.txt
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # pour trouver commun.py
from commun import DOSSIER_SQUELETTES, PAR_PASSAGE, RESULTATS, RESULTATS_COMMUN

# les fichiers suivis : (dossier, chemin) ; 03 et 05 sont dans RESULTATS_COMMUN (le même dossier pour le match 1)
FICHIERS = [(RESULTATS, '02_points_mcp.json'), (RESULTATS_COMMUN, '03_passages.json'),
            (RESULTATS, '04_passages_points.json'), (RESULTATS_COMMUN, '05_homographie.json'),
            (RESULTATS, '07_frappes.csv'), (RESULTATS, '09b_dataset_complet/annotations.csv'),
            (RESULTATS, '09b_dataset_complet/details_techniques.csv'), (RESULTATS, '09b_dataset_complet/points.csv'),
            (RESULTATS, '09b_dataset_complet/dictionnaire_donnees.csv'), (RESULTATS, '09b_dataset_complet/LISEZMOI.md'),
            (RESULTATS, '11_classification/rapport.txt'), (RESULTATS, '11_classification/predictions.csv'),
            (RESULTATS, 'planches_impact/impact_reel.csv')]
NPZ = ['09b_dataset_complet/keypoints.npz', '09b_dataset_complet/keypoints_long.npz']


def court(m):
    return m.hexdigest()[:16]


def empreinte_npz(f):
    """Empreinte du CONTENU d'un .npz : noms et valeurs des tableaux, dans l'ordre alphabétique des noms."""
    d, m = np.load(f, allow_pickle=False), hashlib.sha256()
    for k in sorted(d.files):
        m.update(k.encode())
        m.update(np.ascontiguousarray(d[k]).tobytes())
    return court(m)


def empreintes():
    """Les lignes « nom   empreinte » (« absent » si le fichier n'existe pas)."""
    lignes = []
    for dossier, f in FICHIERS:
        p = dossier / f
        lignes.append(f'{f:48s} {court(hashlib.sha256(p.read_bytes())) if p.exists() else "absent"}')
    for f in NPZ:
        p = RESULTATS / f
        lignes.append(f'{f:48s} {empreinte_npz(p) if p.exists() else "absent"}')
    sq = sorted(DOSSIER_SQUELETTES.glob('passage_*.npz' if PAR_PASSAGE else 'point_*.npz'))
    m = hashlib.sha256()
    for f in sq:
        m.update(f.name.encode())
        m.update(empreinte_npz(f).encode())
    nom = f"06_squelettes/ ({len(sq)} {'passages' if PAR_PASSAGE else 'points'})"
    lignes.append(f'{nom:48s} {court(m)}')
    p = RESULTATS / '09b_dataset_complet/annotations.xlsx'
    if p.exists():
        from openpyxl import load_workbook
        m = hashlib.sha256()
        for ws in load_workbook(p).worksheets:
            for r in ws.iter_rows(values_only=True):
                m.update(repr(r).encode())
        valeur = court(m)
    else:
        valeur = 'absent'
    lignes.append(f"{'09b_dataset_complet/annotations.xlsx (valeurs)':48s} {valeur}")
    return lignes


lignes = empreintes()
if '--ecrire' in sys.argv:
    cible = Path(sys.argv[sys.argv.index('--ecrire') + 1])
    cible.write_text('\n'.join(lignes) + '\n', encoding='utf-8')
    print('\n'.join(lignes))
    print(f'-> nouvelle référence écrite : {cible}')
elif '--comparer' in sys.argv:
    reference = Path(sys.argv[sys.argv.index('--comparer') + 1]).read_text(encoding='utf-8').splitlines()
    differences = [(a, b) for a, b in zip(reference, lignes) if a != b]
    if len(reference) != len(lignes):
        differences.append((f'{len(reference)} lignes dans la référence', f'{len(lignes)} lignes maintenant'))
    if differences:
        print(f'EMPREINTES DIFFÉRENTES ({len(differences)}) :')
        for a, b in differences:
            print(f'  référence : {a}\n  maintenant : {b}')
        sys.exit(1)
    print(f'EMPREINTES IDENTIQUES ({len(lignes)}/{len(lignes)})')
else:
    print('\n'.join(lignes))
