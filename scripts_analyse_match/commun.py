"""Réglages et outils communs à tous les scripts (à lire en premier).

Tous les scripts importent ce fichier. On y règle :
  - où est la vidéo, où écrire les résultats ;
  - le match : son réglage dans MATCHS (identifiant MCP, joueurs, mains, revers, dossier vidéo, cadence FPS),
    choisi par la variable d'environnement PAM_MATCH (par défaut : MATCH_PAR_DEFAUT) ;
  - les morceaux de vidéo et les points à traiter : TOUT LE MATCH par défaut, ou un seul point pour tester.
"""
import glob
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ dossiers
ICI = Path(__file__).resolve().parent                 # le dossier de ces scripts
PAM = ICI.parent                                       # le dossier PAM

# ------------------------------------------------------------------ les matchs
# Chaque match a son réglage. On choisit le match avec la variable d'environnement PAM_MATCH, sans toucher au code :
#   PAM_MATCH=ao2025_qf_djokovic_alcaraz python3 07_detecter_frappes.py
# Sans PAM_MATCH : MATCH_PAR_DEFAUT.
MCP_HOMMES_2020 = ('https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/'
                   'master/charting-m-points-2020s.csv')
MATCHS = {
    'ao2025_qf_djokovic_alcaraz': dict(
        TITRE="Djokovic–Alcaraz, Open d'Australie 2025 (quart de finale)",   # titre du LISEZMOI du dataset (09b)
        MCP_ID='20250121-M-Australian_Open-QF-Novak_Djokovic-Carlos_Alcaraz',
        MCP_CSV=MCP_HOMMES_2020,                         # fichier MCP : hommes (m) / femmes (w), par décennie
        URL_YOUTUBE='https://youtu.be/ATI9B7ZLof8',
        JOUEURS={'1': 'Djokovic', '2': 'Alcaraz'},       # numérotation du MCP
        MAINS={'Djokovic': 'droitier', 'Alcaraz': 'droitier'},         # main forte (bras de frappe, script 09b)
        REVERS={'Djokovic': 'deux mains', 'Alcaraz': 'deux mains'},    # revers à une ou deux mains (script 09b)
        DOSSIER_VIDEO=PAM / '2_Video_match',             # dossier des fichiers match_*.mp4
        FPS=25.0,                                        # cadence de la vidéo (images/s), vérifiée par ffprobe
        # bandeau de score (script 04), en pixels dans l'image 1920x1080 : propre au diffuseur / tournoi
        BANDEAU=dict(ZONE=(40, 900, 760, 120),           # x, y, largeur, hauteur de la zone découpée
                     LIGNES_Y=[36, 80],                  # haut de la ligne du joueur 1 et du joueur 2 dans la zone
                     CHIFFRES_X=(375, 655),              # bande où sont les chiffres
                     SERVEUR_X=(315, 372)),              # zone du petit trait jaune qui indique le serveur
        # script 07 : si aucun point ne vote, joueur 1 en bas de l'image au début du match ? (mesuré sur le point 18)
        J1_EN_BAS_PAR_DEFAUT=True,
        # script 07 : points écartés après contrôle à l'oeil (point_fiable = « non » quoi qu'il arrive), avec la raison
        POINTS_ECARTES={
            218: "2e balle ambiguë (10479,50 s ou 10484,26 s)",
            240: "37 coups : étiquettes décalées à partir du coup 13 (désaccord IA/MCP 15/25), début non garanti",
            24: "passage commencé après le service (attribué par position) : à l'image 16 du service, Djokovic attend",
            67: "passage commencé après le service (attribué par position) ; coup 3 placé sur l'arbitre de chaise",
            79: "décalage des étiquettes détecté par désaccord IA/MCP (8/14), confirmé par inversions coup droit/revers",
            156: "décalage des étiquettes détecté par désaccord IA/MCP (6/13), confirmé par inversions coup droit/revers",
            223: "impacts décalés dans les deux sens (6 sur 8 vérifiées à l'œil, voir impact_reel.csv)",
        },
        # script 09b : frappes retirées SEULES après contrôle à l'oeil (le reste du point est gardé), avec la raison
        FRAPPES_ECARTEES={
            'frappe_113_01': "1re balle (faute) : à l'impact, Djokovic se prépare mais ne frappe pas",
            'frappe_146_08': "impact placé entre deux gestes : le coup droit est plus loin dans le clip",
        },
        # script 09c : points dont l'impact est mesuré à la main, image par image (impact_reel.csv)
        POINTS_A_MESURER=[18, 185],
        # script 12 (sans MCP) : joueur 1 en HAUT de l'image ? réglé à la main sur le point 18 (Djokovic en haut)
        J1_EN_HAUT_SANS_MCP=True,
        # organisation des résultats : False = tout dans resultats/<match>/ (ce match, inchangé) ;
        # True = resultats/<match>/commun/ (03, 05, 06) + avec_mcp/ + sans_mcp/ + comparaison/ (voir PAM_MODE)
        SOUS_DOSSIERS=False,
    ),
    'ao2025_f_sinner_zverev': dict(
        TITRE="Sinner–Zverev, Open d'Australie 2025 (finale)",
        MCP_ID='20250126-M-Australian_Open-F-Jannik_Sinner-Alexander_Zverev',   # 190 points notés
        MCP_CSV=MCP_HOMMES_2020,
        URL_YOUTUBE='https://youtu.be/9_3APf0X_-8',      # « Full Match », chaîne Australian Open, 2:36:52
        JOUEURS={'1': 'Sinner', '2': 'Zverev'},          # numérotation du MCP (Player 1 / Player 2)
        MAINS={'Sinner': 'droitier', 'Zverev': 'droitier'},
        REVERS={'Sinner': 'deux mains', 'Zverev': 'deux mains'},
        # YouTube : 29,97 i/s = diffusion à 25 i/s convertie (1 image sur 6 en double) ; reconvertie en 25 i/s par
        # ffmpeg -vf "decimate=cycle=6,fps=25" (le doublon de chaque groupe de 6 images est retiré)
        DOSSIER_VIDEO=PAM / '2_Video_match' / 'ao2025_f_sinner_zverev',
        FPS=25.0,
        # même réalisation que le match 1 (Open d'Australie 2025, Rod Laver Arena) : bandeau supposé au même endroit,
        # À VÉRIFIER sur une image du nouveau match avant de lancer le 04
        BANDEAU=dict(ZONE=(40, 900, 760, 120), LIGNES_Y=[36, 80], CHIFFRES_X=(375, 655), SERVEUR_X=(315, 372)),
        J1_EN_BAS_PAR_DEFAUT=True,                       # À VÉRIFIER (ne sert que si aucun point ne vote)
        POINTS_ECARTES={},
        FRAPPES_ECARTEES={},
        POINTS_A_MESURER=[],
        J1_EN_HAUT_SANS_MCP=None,                        # À RÉGLER à la main en regardant un point (script 12)
        # script 05, en secours si la calibration automatique échoue (moins de 10 repères) : les 4 coins du court
        # (double) en pixels, [(x, y) proche gauche, proche droit, loin gauche, loin droit] ; None = automatique
        COINS_COURT=None,
        SOUS_DOSSIERS=True,
    ),
}
MATCH_PAR_DEFAUT = 'ao2025_qf_djokovic_alcaraz'
MATCH = os.environ.get('PAM_MATCH', MATCH_PAR_DEFAUT)
if MATCH not in MATCHS:
    raise SystemExit(f"Match inconnu : PAM_MATCH={MATCH}. Matchs réglés dans commun.py : {', '.join(MATCHS)}")
REGLAGE = MATCHS[MATCH]

# les réglages du match choisi, sous les noms que les scripts utilisent déjà
MCP_ID, MCP_CSV, URL_YOUTUBE = REGLAGE['MCP_ID'], REGLAGE['MCP_CSV'], REGLAGE['URL_YOUTUBE']
JOUEURS, MAINS, REVERS = REGLAGE['JOUEURS'], REGLAGE['MAINS'], REGLAGE['REVERS']
FPS = REGLAGE.get('FPS', 25.0)
BANDEAU = REGLAGE['BANDEAU']
DOSSIER_VIDEO = Path(os.environ.get('PAM_VIDEO', REGLAGE['DOSSIER_VIDEO']))

# ------------------------------------------------------------------ où écrire les résultats
# Un dossier PAR MATCH : resultats/<match>/. Pour un match à SOUS_DOSSIERS :
#   resultats/<match>/commun/      ce qui ne dépend pas du MCP, calculé UNE fois : 03, 05, 06 (RESULTATS_COMMUN)
#   resultats/<match>/<PAM_MODE>/  le reste (RESULTATS), selon la variable d'environnement PAM_MODE :
#       avec_mcp (par défaut) : la chaîne normale 02 -> 09b, le corrigé ;
#       sans_mcp              : ce qui se fait sans le MCP (12, 13) ;
#       comparaison           : sans_mcp comparé à avec_mcp.
#   ex. : PAM_MATCH=ao2025_f_sinner_zverev PAM_MODE=sans_mcp python3 12_frappes_sans_mcp.py
# Sans sous-dossiers (match Djokovic–Alcaraz) : RESULTATS_COMMUN = RESULTATS = resultats/<match>/.
MODES = ('avec_mcp', 'sans_mcp', 'comparaison')
BASE_RESULTATS = ICI / 'resultats' / MATCH
if REGLAGE.get('SOUS_DOSSIERS'):
    MODE = os.environ.get('PAM_MODE', 'avec_mcp')
    if MODE not in MODES:
        raise SystemExit(f"Mode inconnu : PAM_MODE={MODE}. Modes possibles : {', '.join(MODES)}")
    RESULTATS_COMMUN, RESULTATS = BASE_RESULTATS / 'commun', BASE_RESULTATS / MODE
else:
    MODE = None
    RESULTATS_COMMUN = RESULTATS = BASE_RESULTATS
RESULTATS_COMMUN.mkdir(parents=True, exist_ok=True)
RESULTATS.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ squelettes (script 06)
# Match sans sous-dossiers (Djokovic–Alcaraz) : un fichier PAR POINT, 06_squelettes/point_XXX.npz (passages du point).
# Match à sous-dossiers : un fichier PAR PASSAGE, 06_squelettes/passage_XXX.npz, pour TOUS les passages du 03
# (le 06 n'a alors pas besoin du MCP) ; les squelettes d'un point = ceux de ses passages, mis bout à bout.
# Les scripts passent par squelettes_du_point() et a_des_squelettes(), qui marchent dans les deux cas.
DOSSIER_SQUELETTES = RESULTATS_COMMUN / '06_squelettes'
PAR_PASSAGE = bool(REGLAGE.get('SOUS_DOSSIERS'))


def fichier_squelettes(passage=None, point=None):
    """Chemin du fichier de squelettes d'un passage (rangement par passage) ou d'un point (rangement par point)."""
    return DOSSIER_SQUELETTES / (f'passage_{passage:03d}.npz' if passage is not None else f'point_{point:03d}.npz')


def a_des_squelettes(num, passages):
    """Le point num a-t-il ses squelettes ? (passages = liste du script 04, qui dit quels passages sont à lui)"""
    if not PAR_PASSAGE:
        return fichier_squelettes(point=num).exists()
    siens = [p for p in passages if p['point'] == num]
    return bool(siens) and all(fichier_squelettes(passage=p['passage']).exists() for p in siens)


def squelettes_du_point(num, passages):
    """Squelettes du point num : (t, kp, passage) = temps (s), squelettes (images x 2 joueurs x 17 x 3), passage
    de chaque image. Rangement par passage : les passages du point (script 04) sont mis bout à bout, dans l'ordre."""
    if not PAR_PASSAGE:
        d = np.load(fichier_squelettes(point=num))
        return d['t'], d['kp'], d['passage']
    morceaux = [np.load(fichier_squelettes(passage=p['passage']))
                for p in sorted((p for p in passages if p['point'] == num), key=lambda p: p['debut'])]
    return (np.concatenate([d['t'] for d in morceaux]), np.concatenate([d['kp'] for d in morceaux]),
            np.concatenate([d['passage'] for d in morceaux]))

# ------------------------------------------------------------------ ce qu'on traite
# TOUT LE MATCH (par défaut) :  MORCEAUX = None  et  POINTS = None

def squelettes_des_passages():
    """Pour le mode SANS MCP (scripts 12, 13) : (passage du 03, t, kp) pour CHAQUE passage du 03 qui a des
    squelettes, dans l'ordre du match. Rangement par passage : tous les passages du 03. Rangement par point (match
    Djokovic–Alcaraz) : seuls les passages dont le 06 a calculé les squelettes, c'est-à-dire ceux que le 04 a reliés
    à un point (le 06 de ce match a été lancé point par point)."""
    passages = json.load(open(RESULTATS_COMMUN / '03_passages.json'))
    if PAR_PASSAGE:
        for p in passages:
            if fichier_squelettes(passage=p['passage']).exists():
                d = np.load(fichier_squelettes(passage=p['passage']))
                yield p, d['t'], d['kp']
        return
    par_passage = {}
    for f in sorted(DOSSIER_SQUELETTES.glob('point_*.npz')):
        d = np.load(f)
        for n in np.unique(d['passage']):
            m = d['passage'] == n
            par_passage[int(n)] = (d['t'][m], d['kp'][m])
    for p in passages:
        if p['passage'] in par_passage:
            yield (p, *par_passage[p['passage']])


# mode SANS MCP (scripts 12, 13, 14) : un sous-dossier sans_mcp/ pour tous les matchs (resultats/<match>/sans_mcp/)
RESULTATS_SANS_MCP = BASE_RESULTATS / 'sans_mcp'

# TEST RAPIDE sur le point 18 : MORCEAUX = [0]   et  POINTS = [18]   (vidéo en un seul fichier : match_000.mp4)
MORCEAUX = [0]             # morceaux de vidéo analysés par les scripts 03 et 04 (None = tous)
POINTS = None              # points traités par les scripts 06 à 10 (None = tous ceux retrouvés dans la vidéo)
                           # échantillon utilisé pour la mise au point : sorted(set(range(1, 262, 6)) | {18, 185})

# vidéo résumée (script 10) : on garde AVANT secondes avant chaque frappe et APRES secondes après ;
# deux frappes proches sont réunies en un seul extrait (un échange entier reste d'un seul tenant)
AVANT, APRES = 1.0, 1.0


def points_a_traiter(passages):
    """Numéros des points à traiter : ceux retrouvés dans la vidéo (script 04), filtrés par POINTS."""
    trouves = sorted({p['point'] for p in passages if p['point']})
    return [n for n in trouves if POINTS is None or n in POINTS]


# ------------------------------------------------------------------ lecture de la vidéo
class Video:
    """La vidéo en plusieurs morceaux (match_000.mp4, match_001.mp4…) vue comme UN seul film.
    Tous les temps sont en secondes depuis le début du match."""

    def __init__(self, dossier=DOSSIER_VIDEO, motif='match_*.mp4'):
        self.fichiers = sorted(glob.glob(str(Path(dossier) / motif)))
        if not self.fichiers:
            raise FileNotFoundError(f'Aucune vidéo {motif} dans {dossier} : lancer 01_telecharger_video.py')
        # durée exacte de chaque morceau (ffprobe) -> instant de début de chaque morceau
        self.durees = [float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                                      '-of', 'csv=p=0', f])) for f in self.fichiers]
        self.debuts = list(np.cumsum([0.0] + self.durees[:-1]))
        self.largeur, self.hauteur, self.fps = 1920, 1080, FPS
        # CONTRÔLE de la cadence : tous les calculs (numéros d'image, fenêtres de 26 images, écarts entre coups,
        # retard du son) supposent FPS images/s. Une vidéo à une autre cadence fausserait tout sans prévenir.
        for f in self.fichiers:
            num, den = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                                'stream=avg_frame_rate', '-of', 'csv=p=0', f]).decode().strip().split('/')
            cadence = float(num) / float(den or 1)
            if abs(cadence - FPS) > 0.01:
                raise SystemExit(f"ARRÊT : {Path(f).name} est à {cadence:.3f} images/s, mais le réglage du match "
                                 f"{MATCH} dit FPS = {FPS:g} (commun.py). Corriger FPS dans MATCHS, ou ré-encoder la "
                                 f"vidéo à {FPS:g} images/s (ffmpeg -i entree.mp4 -r {FPS:g} sortie.mp4).")

    def localiser(self, t):
        """Temps du match -> (numéro du morceau, temps dans ce morceau)."""
        for i, (d0, d) in enumerate(zip(self.debuts, self.durees)):
            if d0 <= t < d0 + d:
                return i, t - d0
        return len(self.fichiers) - 1, t - self.debuts[-1]

    def lire(self, t0, t1, taille=None):
        """Donne les images une par une entre t0 et t1 : (temps, image). ffmpeg décode, Python reçoit les pixels.
        ATTENTION : on démarre TOUJOURS sur une image exacte. Si on demande à ffmpeg de partir ENTRE deux images
        (ex. 6973,5 s = image 174337,5), il renvoie l'image suivante… en DOUBLE (174338, 174338, 174339…) : le temps
        t0 + n / fps de chaque image serait alors trop grand d'une image sur tout le passage (défaut trouvé le
        2 décembre 2026 : squelettes du 06 en retard d'une image sur la moitié des passages). On avance donc t0 à
        l'image suivante, et jamais avant 0 (une lecture demandée à -0,5 s commence à l'image 0, au temps 0)."""
        t0 = max(0, math.ceil(t0 * self.fps - 1e-6)) / self.fps     # 1re image exacte à partir de t0
        i, tl = self.localiser(t0)
        L, H = taille or (self.largeur, self.hauteur)
        cmd = ['ffmpeg', '-v', 'error', '-ss', f'{max(0, tl):.3f}', '-i', self.fichiers[i], '-t', f'{max(0, t1 - t0):.3f}']
        if taille:
            cmd += ['-vf', f'scale={L}:{H}']
        cmd += ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        n = 0
        while True:
            b = p.stdout.read(L * H * 3)
            if len(b) < L * H * 3:
                break
            yield t0 + n / self.fps, np.frombuffer(b, np.uint8).reshape(H, L, 3).copy()
            n += 1
        p.stdout.close()
        p.wait()

    def image(self, t, crop=None):
        """Une seule image à l'instant t (crop = (x, y, largeur, hauteur) pour une zone)."""
        i, tl = self.localiser(t)
        L, H = self.largeur, self.hauteur
        cmd = ['ffmpeg', '-v', 'error', '-ss', f'{max(0, tl):.3f}', '-i', self.fichiers[i], '-frames:v', '1']
        if crop:
            x, y, L, H = crop
            cmd += ['-vf', f'crop={L}:{H}:{x}:{y}']
        b = subprocess.check_output(cmd + ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'])
        return np.frombuffer(b[:L * H * 3], np.uint8).reshape(H, L, 3).copy() if len(b) >= L * H * 3 else None


def numero_image(t, fps=FPS):
    """Temps (s) -> numéro de l'image dans la vidéo (un nombre ou un tableau).
    ATTENTION aux « demi-images » : un passage qui commence à X,5 s donne des temps du type 217503,5 images.
    ffmpeg, à qui on demande la vidéo à partir de ce temps, renvoie l'image SUIVANTE (217504) : on arrondit donc
    les 0,5 vers le haut, avec floor(x + 0,5). Surtout pas np.round / round, qui arrondissent 0,5 vers le nombre
    PAIR : 217503,5 et 217504,5 donneraient tous les deux 217504, et une image sur deux serait perdue.
    (+ 1e-6 : marge pour les erreurs de calcul, ex. 217503,4999999 au lieu de 217503,5)"""
    n = np.floor(np.asarray(t, dtype=float) * fps + 0.5 + 1e-6).astype(int)
    return int(n) if n.ndim == 0 else n


def vers_metres(H, pts):
    """Pixels -> mètres sur le court, avec l'homographie H du script 05."""
    import cv2
    pts = np.asarray(pts, np.float32).reshape(1, -1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64))[0]
