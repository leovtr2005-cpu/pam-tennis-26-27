"""ÉTAPE 9b – Le dataset COMPLET : une ligne par frappe, 6 médias par frappe, et sa documentation.

Version enrichie du script 09 (qui reste utilisable tel quel). Pour chaque frappe placée par le script 07 :
  - annotations.csv (36 colonnes) : l'essentiel, pour quelqu'un qui découvre le dataset ;
    details_techniques.csv (29 colonnes) : tout le reste ; les deux fichiers se relient par la colonne id.
    L'UNITÉ est dans le nom de chaque colonne (_s, _m, _px, _tronc_par_s, _0a1, _nb…) ;
    dictionnaire_donnees.csv décrit chaque colonne des deux fichiers ;
    annotations.xlsx : le même contenu que annotations.csv pour Excel / Numbers (nombres typés, en-têtes colorés
    par groupe, filtres, médias en liens cliquables, dictionnaire en 2e onglet) ; le CSV reste la référence Python ;
  - 6 médias, sur EXACTEMENT la fenêtre du squelette : 26 images (15 avant l'impact, 10 après),
    l'impact est la 16e image (indice 15) :
      clips_bruts/    1920x1080, avec le son, sans dessin
      clips_annotes/  1920x1080, avec le son, squelette du frappeur + identifiant, joueur, coup, IMPACT
      clips_zoom/     256x256 sur le frappeur, cadre mobile qui le suit (2 x sa taille), sans dessin ni son
      images_impact/  l'image de l'impact : plan entier, zoom, zoom avec squelette
  - keypoints.npz (fenêtre de 26 images, frappeur) et keypoints_long.npz (61 images, de -30 à +30,
    frappeur ET adversaire) ;
  - points.csv (une ligne par point) et LISEZMOI.md.
Toutes les fenêtres sont repérées par le NUMÉRO D'IMAGE dans la vidéo (temps x 25), comme le script 06 :
les squelettes et les images des clips correspondent donc image par image.
Ce qui dépend des joueurs (droitier/gaucher, revers à une ou deux mains) est dans commun.py (MAINS, REVERS).

CONTRÔLE DE VRAISEMBLANCE : une frappe aux valeurs impossibles passe en a_verifier = oui, même si le 07 ne l'a
pas signalée : joueur en gros plan (taille > 350 px : ce n'est pas la caméra principale), vitesse du poignet
> 80 tronc/s, frappeur hors de x = -2..13 m, frappeur et adversaire du même côté du filet, serveur DANS le court
(1 m < y < 22,77 m). La colonne raison_a_verifier dit pourquoi, pour TOUTES les frappes a_verifier (y compris
celles signalées par le 07 : écart anormal avec la frappe voisine, ou signal du poignet faible).
CONTRÔLE DE QUALITÉ (retours de l'encadrant) : a_verifier = oui aussi si le squelette saute sur une autre personne
(arbitre, ramasseur), s'il manque 5 articulations ou plus à l'impact, si 10 images ou plus de la fenêtre n'ont pas de
squelette, ou si la fenêtre change de plan caméra. Si l'IMAGE DE L'IMPACT elle-même n'est pas filmée par la caméra
principale (gros plan, autre caméra, logo), les positions en mètres sont VIDÉES : une case vide vaut mieux qu'une
position fausse.
DÉSACCORD IA/MCP : si la prédiction du script 11 (validation croisée par point) diffère de l'étiquette MCP sur plus
de 40 % des frappes d'un point (au moins 4), tout le point passe en a_verifier (étiquettes sans doute décalées).
Le 09b lit les prédictions du DERNIER 11 : enchaîner 09b -> 11 -> 09b -> 11 (chaine_match_complet.sh le fait).
FRAPPES_ECARTEES : frappes retirées seules après contrôle à l'oeil (le reste du point est gardé).
verifie_a_la_main est rempli à partir des contrôles déjà faits : « étiquette OK » pour les frappes du contrôle
visuel (controle_etiquettes/liste_graine_2026.csv), « impact mesuré » pour celles de planches_impact/impact_reel.csv.

Par défaut on ne garde que les points FIABLES (script 07) ; GARDER_DOUTEUX = True pour tout garder.
Les médias déjà faits sont sautés (on peut arrêter et relancer) ; le CSV est toujours réécrit.
Résultat : resultats/09b_dataset_complet/
"""
import csv
import json
import subprocess

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

from commun import (FPS, JOUEURS, MAINS, numero_image, POINTS, REGLAGE, RESULTATS, RESULTATS_COMMUN, REVERS,
                    squelettes_du_point, vers_metres, Video)

GARDER_DOUTEUX = False
AVANT, APRES = 15, 10            # fenêtre courte : 26 images, impact à l'indice 15
LONG = 30                        # fenêtre longue : 61 images, impact à l'indice 30
ZOOM = 256                       # côté des images zoomées, en pixels
SR = 16000                       # fréquence du son extrait (comme le script 07)
LARG, LONGUEUR = 10.97, 23.77    # dimensions du court (repère du script 05)
# contrôle de vraisemblance : au-delà, la frappe passe en a_verifier = oui (voir raison_a_verifier)
TAILLE_MAX_PX = 350              # joueur plus grand : gros plan, pas la caméra principale
VITESSE_MAX = 80                 # vitesse du poignet (tronc/s) au-delà : saut du squelette, pas un geste
X_MIN, X_MAX = -2.0, 13.0        # position latérale possible du frappeur (m)
SERVICE_Y = (1.0, LONGUEUR - 1.0)  # serveur à plus d'1 m à l'intérieur du court : impossible
# frappes au delà desquelles le 07 juge un écart anormal (mêmes valeurs que le 07, étape 4c)
ECART_MIN, ECART_MAX, ECART_MIN_RETOUR, SEUIL_FIABLE = 0.6, 2.0, 0.3, 0.9
# contrôle de qualité des squelettes et du plan (retours de l'encadrant) : au-delà, a_verifier = oui
ARTICULATIONS_MAX = 5            # articulations manquantes à l'impact (17 = pas de squelette du tout)
IMAGES_SANS_SQ_MAX = 10          # images de la fenêtre (26) sans squelette du frappeur
MARGE_06 = (0.5, 0.3)            # le 06 lit chaque passage de debut - 0,5 s à fin + 0,3 s : au-delà, autre plan
RESSEMBLANCE_MIN = 0.5           # image de l'impact comparée au court vide du 05 : en dessous, autre plan caméra
                                 # (mesuré sur le match 1 : 0,00 à 0,33 pour un autre plan, 0,62 à 0,99 sinon)
# clip zoom : cadre MOBILE qui suit le frappeur (un cadre fixe sur 26 images devenait énorme dès qu'il courait)
CADRE_ZOOM = 2.0                 # côté du cadre = 2 x la taille du joueur
LISSAGE_ZOOM = 3                 # centre du cadre lissé sur 7 images (± 3) : le cadre suit sans trembler
SAUT_TAILLES, SAUT_PX = 2.5, 40  # squelette à plus de 2,5 tailles + 40 px de sa position à l'impact : il a sauté
                                 # sur une autre personne (arbitre de chaise, ramasseur) -> image ignorée pour le cadre

video = Video()
points = {p['point']: p for p in json.load(open(RESULTATS / '02_points_mcp.json', encoding='utf-8'))}
tous_passages = json.load(open(RESULTATS / '04_passages_points.json'))
H = np.array(json.load(open(RESULTATS_COMMUN / '05_homographie.json'))['H_pixel_vers_metres'])


def vignette(img):
    """Image -> vignette 64x36 en niveaux de gris, de moyenne 0 et de longueur 1 (comme le script 03) : le produit
    scalaire de deux vignettes est leur ressemblance (1 = identiques)."""
    g = cv2.resize(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (192, 108), interpolation=cv2.INTER_AREA),
                   (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / max(np.linalg.norm(g), 1e-6)


REF_CAMERA = vignette(cv2.imread(str(RESULTATS_COMMUN / '05_court_vide.jpg')))     # caméra principale (script 05)
toutes = list(csv.DictReader(open(RESULTATS / '07_frappes.csv', encoding='utf-8-sig'), delimiter=';'))
toutes = [f for f in toutes if POINTS is None or int(f['point']) in POINTS]
# frappes écartées SEULES après contrôle à l'oeil (le reste de leur point est gardé), avec la raison
FRAPPES_ECARTEES = REGLAGE['FRAPPES_ECARTEES']        # propres à chaque match : réglage du match (commun.py)
frappes = toutes if GARDER_DOUTEUX else [f for f in toutes if f['point_fiable'].startswith('oui')]   # oui, oui sauf N
frappes = [f for f in frappes if f"frappe_{int(f['point']):03d}_{int(f['rang']):02d}" not in FRAPPES_ECARTEES]


def lire_si_existe(chemin):
    return list(csv.DictReader(open(chemin, encoding='utf-8-sig'), delimiter=';')) if chemin.exists() else []


# contrôles faits à la main (pour verifie_a_la_main)
etiquette_ok = {l['id'] for l in lire_si_existe(RESULTATS / 'controle_etiquettes' / 'liste_graine_2026.csv')
                if l['joueur_correct'] == 'oui' and l['type_coup_correct'] == 'oui'}
impact_mesure = {l['id'] for l in lire_si_existe(RESULTATS / 'planches_impact' / 'impact_reel.csv')
                 if l.get('image_contact_absolue', '').strip() or l.get('image_contact_reelle', '').strip()}

# contrôle « désaccord IA/MCP par point » : prédictions du DERNIER lancement du script 11 (validation croisée par
# point : le point n'a pas servi à entraîner le modèle qui le prédit). Un point où la prédiction diffère de
# l'étiquette MCP sur plus de SEUIL_DESACCORD de ses frappes (au moins MIN_FRAPPES_DESACCORD) a sans doute des
# étiquettes décalées : toutes ses frappes passent en a_verifier. SÉCURITÉ : les ids de predictions.csv doivent
# être EXACTEMENT les frappes du dataset à 4 classes ; sinon (dataset changé depuis le 11) on n'applique rien et on
# le dit -> relancer 09b -> 11 -> 09b -> 11 (c'est ce que fait controles/chaine_match_complet.sh).
SEUIL_DESACCORD, MIN_FRAPPES_DESACCORD = 0.40, 4      # le calcul est fait avant la boucle des frappes (étape 0)

sortie = RESULTATS / '09b_dataset_complet'
DOSSIERS = {'brut': 'clips_bruts', 'annote': 'clips_annotes', 'zoom': 'clips_zoom', 'images': 'images_impact'}
for d in DOSSIERS.values():
    (sortie / d).mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ les colonnes des 2 fichiers (dans l'ordre)
# (fichier, nom, groupe, unité, comment c'est calculé, fiabilité) -> sert aussi à écrire dictionnaire_donnees.csv
# Règle : l'unité est dans le nom (_s secondes, _m mètres, _px pixels, _tronc tailles de tronc, _0a1, _nb…).
A, D = 'annotations.csv', 'details_techniques.csv'
J1, J2 = JOUEURS['1'], JOUEURS['2']
COLONNES = [
    # ---- annotations.csv : l'essentiel (36 colonnes), dans l'ordre de lecture, par groupes
    # repere
    (A, 'id', 'repere', '', 'frappe_PPP_CC : numéro du point (3 chiffres) et rang du coup dans le point '
     '(2 chiffres) ; relie les 2 fichiers, les médias et les .npz', 'fiable'),
    (A, 'point', 'repere', '', 'numéro du point dans le Match Charting Project (MCP)', 'fiable'),
    (A, 'score', 'repere', '', f'score avant le point, toujours dans l ordre {J1}-{J2} : '
     f'« set 1 · jeux 2-0 · points 30-40 · service {J1} »', 'fiable'),
    (A, 'balle_de_break', 'repere', 'oui/non', 'le relanceur gagne le jeu s il gagne ce point (vide au tie-break)', 'fiable'),
    # qui
    (A, 'joueur', 'qui', '', 'le frappeur (MCP)', 'fiable'),
    (A, 'adversaire', 'qui', '', "l'autre joueur", 'fiable'),
    (A, 'frappeur_est_serveur', 'qui', 'oui/non', 'le frappeur est-il le serveur ?', 'fiable'),
    # dans le point
    (A, 'coup', 'dans le point', 'rang sur nb', "rang du coup dans le point « sur » le nombre de coups du point "
     "dans le MCP, ex. « 3 sur 12 » (un 1er service faute compte ; écrit en toutes lettres car Excel transforme "
     "« 3/12 » en date) ; rang_coup (nombre seul, pour trier) est dans details_techniques.csv", 'fiable'),
    (A, 'balle', 'dans le point', '', '1re, 2e, ou 1re (faute) : coup joué pendant une 1re balle de service faute', 'fiable'),
    (A, 't_impact_s', 'dans le point', 's', "instant de l'impact depuis le début de la vidéo (script 07)", 'moyen (± 1 image)'),
    (A, 't_impact_video_hms', 'dans le point', 'h:mm:ss.cc', 't_impact_s au format lecteur vidéo, pour retrouver la frappe '
     'à la main', 'moyen (± 1 image)'),
    # le coup
    (A, 'type_coup', 'le coup', '', 'type de coup du MCP (18 types)', 'fiable'),
    (A, 'classe', 'le coup', '', 'type de coup regroupé en 5 classes : Service, Coup droit, Revers, Slice, Autre', 'fiable'),
    (A, 'direction', 'le coup', '', 'direction du coup (MCP) : vers CD, milieu, vers revers ; service : extérieur, '
     'au corps, au T', 'fiable'),
    (A, 'profondeur', 'le coup', '', 'profondeur notée par le MCP : court, mi-profond, profond', 'fiable'),
    (A, 'issue', 'le coup', '', 'ce que devient la balle : gagnant (*), faute directe (@), faute provoquée (#), '
     'service faute (service sans symbole de fin mais avec une faute), sinon en jeu', 'fiable'),
    # position
    (A, 'x_m', 'position', 'm', 'position latérale du frappeur : médiane du milieu des chevilles sur les images -15 à -5 '
     "(avant l'impact, pieds au sol), convertie avec l'homographie ; 0 = couloir de gauche de l'image ; si ces images "
     "n'ont pas de squelette : repli sur les images disponibles de -30 à -1 (voir position_images) ; VIDE si l'image "
     "de l'impact n'est pas filmée par la caméra principale (toutes les colonnes de position sont alors vides)",
     'moyen (± quelques dizaines de cm au fond)'),
    (A, 'y_m', 'position', 'm', 'position en longueur, même calcul ; 0 = ligne de fond du bas, 23,77 = celle du haut', 'moyen'),
    (A, 'dist_ligne_fond_m', 'position', 'm', 'distance du frappeur à SA ligne de fond ; positive = derrière la ligne', 'moyen'),
    (A, 'adversaire_x_m', 'position', 'm', "position latérale de l'adversaire, même calcul (images -15 à -5)", 'moyen'),
    (A, 'adversaire_y_m', 'position', 'm', "position en longueur de l'adversaire, même calcul", 'moyen'),
    # geste
    (A, 'vitesse_poignet_tronc_par_s', 'geste', 'tailles de tronc / s', 'vitesse du poignet le plus rapide (calcul du '
     'script 07), maximum sur les images -5 à +3', 'moyen (sous-estimée : poignet flou à 25 images/s)'),
    (A, 'hauteur_poignet_tronc', 'geste', 'tailles de tronc', "(y moyen des épaules - y du poignet) / taille du tronc, "
     "à l'impact ; poignet = le plus rapide au moment du pic de vitesse (moyenne des 2 poignets pour un revers à "
     'deux mains) ; positif = au-dessus des épaules', 'moyen'),
    (A, 'taille_joueur_px', 'geste', 'px', 'médiane sur les 26 images de l écart vertical nez -> chevilles', 'fiable'),
    # fiabilite
    (A, 'point_fiable', 'fiabilite', 'oui / oui sauf N frappe(s) / non', "contrôle qualité du point (script 07) : oui = "
     "toutes les frappes du MCP placées avec un signal net ; « oui sauf 1 frappe » = une seule frappe a un signal "
     "faible (ce n'est pas un service et son image est valide) : le point est gardé et cette frappe est marquée "
     "a_verifier = oui ; « oui sauf N frappes » = point gardé EN PARTIE (au moins 60 % de frappes sûres), les N "
     "autres frappes sont marquées a_verifier = oui ; non = point écarté du dataset (sauf avec GARDER_DOUTEUX)", 'moyen'),
    (A, 'a_verifier', 'fiabilite', 'oui/non', 'frappe suspecte, à contrôler sur video_squelette avant de s en servir : '
     "signalée par le script 07 (écart anormal avec la frappe voisine, ou signal du poignet faible) OU valeur "
     "impossible (contrôle de vraisemblance du 09b) OU squelette / plan douteux (contrôle de qualité du 09b) ; le "
     "pourquoi est dans raison_a_verifier",
     'moyen (repère des erreurs grossières, pas toutes)'),
    (A, 'raison_a_verifier', 'fiabilite', '', "pourquoi a_verifier = oui (vide sinon), raisons séparées par « + » (pas « ; », séparateur du CSV) : "
     "écart anormal avec le coup précédent / suivant (07) ; signal du poignet faible (07) ; gros plan (taille > "
     f"{TAILLE_MAX_PX} px) ; vitesse du poignet > {VITESSE_MAX} ; x hors de [{X_MIN:g} ; {X_MAX:g}] m ; frappeur et "
     f"adversaire du même côté du filet ; serveur dans le court ({SERVICE_Y[0]:g} m < y < {SERVICE_Y[1]:g} m) ; "
     f"pas de pop de raquette / frappeur à un endroit impossible (07) ; désaccord IA/MCP du point (prédiction du "
     f"script 11 différente de l'étiquette sur plus de {SEUIL_DESACCORD:.0%} des frappes du point) ; squelette sur une "
     f"autre personne ; pas de squelette / squelette incomplet à l'impact (au moins {ARTICULATIONS_MAX} articulations "
     f"manquantes) ; au moins {IMAGES_SANS_SQ_MAX} images sans squelette sur 26 ; changement de plan dans la fenêtre du "
     f"clip ; image de l'impact sur un autre plan caméra (positions vidées)", 'fiable'),
    (A, 'verifie_a_la_main', 'fiabilite', '', "contrôles faits à la main : « étiquette OK » (joueur et type de coup "
     "vérifiés, controle_etiquettes/liste_graine_2026.csv), « impact mesuré » (contact balle-raquette noté image par "
     "image, planches_impact/impact_reel.csv) ; vide = pas encore vérifiée, à compléter par l'équipe", ''),
    (A, 'confiance_squelette_0a1', 'fiabilite', '0 à 1', 'confiance moyenne des 17 articulations du frappeur sur les '
     'images de la fenêtre qui ont un squelette', 'fiable'),
    (A, 'images_squelette_manquantes_nb', 'fiabilite', 'nombre (sur 26)', 'images de la fenêtre (26) sans squelette du '
     "frappeur ; souvent au 1er service, quand le suivi n'accroche le serveur qu'au dernier moment", 'fiable'),
    # fichiers
    (A, 'photo_zoom', 'fichiers', 'chemin', "image de l'impact, zoom 256x256 centré sur le frappeur (cadre_photo_px), "
     'sans squelette', ''),
    (A, 'photo_zoom_squelette', 'fichiers', 'chemin', "image de l'impact, zoom 256x256 avec le squelette", ''),
    (A, 'photo_plan', 'fichiers', 'chemin', "image de l'impact, plan entier 1920x1080", ''),
    (A, 'video_brute', 'fichiers', 'chemin', 'clip 1920x1080, 26 images, avec le son, sans dessin', ''),
    (A, 'video_squelette', 'fichiers', 'chemin', 'même clip avec squelette du frappeur, identifiant, joueur, coup, IMPACT', ''),
    (A, 'video_zoom', 'fichiers', 'chemin', 'clip 256x256 sur le frappeur, cadre MOBILE qui le suit (2 x sa taille ; cadre_video_px = '
     'son carré à l image de l impact), sans dessin', ''),
    # ---- details_techniques.csv : tout le reste (29 colonnes)
    (D, 'id', 'identification', '', 'même identifiant que dans annotations.csv', 'fiable'),
    (D, 'rang_coup', 'identification', '', 'rang du coup dans la liste MCP du point (un 1er service faute compte), en nombre : pour trier', 'fiable'),
    (D, 'cote_image', 'identification', '', 'bas ou haut de l image : côté du frappeur déduit par le script 07',
     'moyen (vote du script 07)'),
    (D, 'image_impact_num', 'temps', "numéro d'image", "numéro de l'image de l'impact dans match_000.mp4 (temps x 25) "
     '= 16e image des clips', 'moyen (± 1 image)'),
    (D, 'ecart_coup_precedent_s', 'temps', 's', 'écart avec la frappe placée juste avant dans le point (vide pour la 1re)', 'moyen'),
    (D, 'ecart_coup_suivant_s', 'temps', 's', 'écart avec la frappe placée juste après dans le point (vide pour la '
     'dernière)', 'moyen'),
    (D, 'set', 'contexte', '', 'numéro du set', 'fiable'),
    (D, 'jeux_j1_j2', 'contexte', '', f'jeux dans le set avant le point, {J1} d abord', 'fiable'),
    (D, 'score_jeu_serveur_dabord', 'contexte', '', 'score du jeu avant le point, SERVEUR d abord (convention du MCP)', 'fiable'),
    (D, 'serveur', 'contexte', '', 'le serveur du point', 'fiable'),
    (D, 'nb_coups_point', 'contexte', '', 'nombre de coups du point dans le MCP', 'fiable'),
    (D, 'dernier_coup', 'contexte', 'oui/non', 'dernier coup du point ?', 'fiable'),
    (D, 'gagnant_point', 'contexte', '', 'le joueur qui gagne le point', 'fiable'),
    (D, 'faute', 'coup', '', 'type de faute (MCP) : filet, large, long, large et long, mal touché…', 'fiable'),
    (D, 'filet_touche', 'coup', 'oui/non', "la balle touche le filet : symbole ';' dans code_mcp_coup", 'fiable'),
    (D, 'code_mcp_coup', 'coup', '', 'morceau du code MCP qui décrit ce coup (ex. f2)', 'fiable'),
    (D, 'code_mcp_point', 'coup', '', 'code MCP complet de la balle jouée (1re ou 2e)', 'fiable'),
    (D, 'decalage_centre_m', 'position', 'm', 'décalage du frappeur par rapport au centre du court ; positif = vers '
     'SA droite', 'moyen'),
    (D, 'deplacement_avant_m', 'position', 'm', 'distance entre la position médiane sur les images -30 à -26 et celle '
     'sur -15 à -5 (≈ 0,8 s de déplacement) ; souvent vide pour le service (passage qui commence trop tard)', 'moyen'),
    (D, 'adversaire_dist_ligne_fond_m', 'position', 'm', "distance de l'adversaire à SA ligne de fond ; positive = "
     'derrière', 'moyen'),
    (D, 'position_images', 'position', '', 'images (par rapport à l impact) qui ont servi à x_m, y_m : « -15 à -5 '
     '(11 images) » normalement, « repli : ... » si on a dû prendre d autres images avant l impact (ex. 1er service '
     'quand le suivi commence tard : le serveur peut alors être en extension, pieds décollés, et paraître un peu '
     'plus loin) ; « aucune » si case vide', 'fiable'),
    (D, 'adversaire_position_images', 'position', '', 'même chose pour adversaire_x_m, adversaire_y_m', 'fiable'),
    (D, 'bras_frappe', 'geste', '', 'déduit (pas mesuré) de commun.py : droit/gauche selon MAINS ; deux mains pour '
     'un Revers si REVERS le dit', 'fiable'),
    (D, 'son_detecte', 'qualite', 'oui/non', "un « pop » de balle (détecteur du script 07) à moins de 0,12 s de "
     "l'impact", 'moyen'),
    (D, 'ecart_son_s', 'qualite', 's', "écart entre l'impact et le pop de balle le plus proche (positif = son après)", 'moyen'),
    (D, 'score_detection', 'qualite', '', 'score du placement de la frappe (script 07)', 'moyen'),
    (D, 'articulations_manquantes_nb', 'qualite', 'nombre', "articulations de confiance < 0,3 à l'image de l'impact "
     '(17 = pas de squelette)', 'fiable'),
    (D, 'cadre_photo_px', 'fichiers', 'px', 'x,y,côté du carré découpé dans l image 1920x1080 pour les photos '
     "zoomées : centré sur le frappeur à l'impact, 1,5 fois son squelette (point de la photo = (point de l image "
     '- (x, y)) x 256 / côté)', 'fiable'),
    (D, 'cadre_video_px', 'fichiers', 'px', "x,y,côté du carré découpé pour le clip zoom À L'IMAGE DE L'IMPACT. Le "
     'cadre est MOBILE : même côté sur les 26 images (2 x la taille du joueur), centre qui suit le milieu du '
     'squelette, lissé sur 7 images ; les images où le squelette a sauté sur une autre personne sont ignorées',
     'fiable'),
]

OS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
      (0, 5), (0, 6)]                               # paires d'articulations à relier (comme le script 08)
JAUNE, ORANGE, ROUGE = (0, 230, 255), (0, 140, 255), (0, 0, 255)
ISSUES = {'*': 'gagnant', '@': 'faute directe', '#': 'faute provoquée'}


# ------------------------------------------------------------------ petits outils
def classe(type_coup):
    """18 types du MCP -> 5 classes pour l'IA (comme le script 09)."""
    if type_coup in ('Service', 'Coup droit', 'Revers'):
        return type_coup
    return 'Slice' if type_coup.startswith('Slice') else 'Autre'


def issue(cp):
    """Ce que devient la balle : symbole de fin du MCP, sinon service faute, sinon en jeu."""
    if cp['fin'] in ISSUES:
        return ISSUES[cp['fin']]
    if cp['type'] == 'Service' and cp['faute']:
        return 'service faute'                          # le MCP ne met pas de symbole de fin sur un service faute
    return 'en jeu'


def hms(t):
    """704.48 -> '0:11:44.48' (format d'un lecteur vidéo)."""
    return f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}'


def arrondi(v, n=2):
    """Nombre arrondi, ou case vide s'il n'a pas pu être calculé."""
    return '' if v is None or not np.isfinite(v) else round(float(v), n)


def balle_de_break(pt):
    """Le relanceur gagne-t-il le jeu s'il gagne ce point ? (vide au tie-break)"""
    if pt['jeux'] == [6, 6]:
        return ''
    srv, rel = pt['score_serveur'].split('-')
    return 'oui' if rel == 'AD' or (rel == '40' and srv in ('0', '15', '30')) else 'non'


def bras(joueur, type_coup):
    """Bras de frappe DÉDUIT des réglages de commun.py (pas mesuré sur la vidéo)."""
    if type_coup == 'Revers' and REVERS[joueur] == 'deux mains':
        return 'deux mains'
    return 'droit' if MAINS[joueur] == 'droitier' else 'gauche'


def position(kp):
    """kp (images, 17, 3) -> ((x, y) en mètres ou None, numéros des images utilisées dans kp) :
    médiane du milieu des chevilles, sur les images où les 2 chevilles ont une confiance > 0,3."""
    pieds = kp[:, [15, 16]]
    ok = (pieds[:, :, 2] > 0.3).all(axis=1)            # NaN > 0.3 donne False : images sans squelette ignorées
    if not ok.any():
        return None, np.array([], int)
    return vers_metres(H, [np.median(pieds[ok][:, :, :2].mean(axis=1), axis=0)])[0], np.where(ok)[0]


def position_avant_impact(sq):
    """sq = fenêtre longue (61 images, impact à l'indice LONG). Position sur les images -15 à -5 (pieds au sol) ;
    si aucune n'a les 2 chevilles, REPLI sur toutes les images disponibles de -30 à -1.
    -> ((x, y) ou None, texte des images utilisées, pour la colonne position_images)"""
    for debut, fin, repli in ((-15, -5, False), (-30, -1, True)):
        p, idx = position(sq[LONG + debut:LONG + fin + 1])
        if p is not None:
            imgs = idx + debut                          # numéros d'image par rapport à l'impact
            texte_images = f'{imgs.min()} à {imgs.max()} ({len(imgs)} images)'
            return p, ('repli : ' + texte_images) if repli else texte_images
    return None, 'aucune'


def ligne_fond_et_centre(p, cote):
    """Distance à SA ligne de fond (positive = derrière) et décalage vers SA droite.
    Joueur du bas (cote 0) : il regarde vers le haut de l'image, sa droite = x croissant. Joueur du haut : l'inverse."""
    if p is None:
        return None, None
    x, y = p
    return (-y, x - LARG / 2) if cote == 0 else (y - LONGUEUR, LARG / 2 - x)


def vitesses_poignets(kp):
    """Même calcul que vitesse_poignet du script 07, mais on garde aussi la vitesse de CHAQUE poignet.
    kp (images, 17, 3) -> (vitesse du plus rapide [images], vitesse de chaque poignet [images, 2], tronc),
    en tailles de tronc par IMAGE."""
    n = len(kp)
    with np.errstate(all='ignore'):
        tronc = np.nanmedian(np.linalg.norm(kp[:, [5, 6], :2].mean(1) - kp[:, [11, 12], :2].mean(1), axis=1))
    if not np.isfinite(tronc) or tronc < 5:
        return np.full(n, np.nan), np.full((n, 2), np.nan), np.nan
    w = kp[:, [9, 10], :2].copy()                       # les deux poignets
    w[~(kp[:, [9, 10], 2] >= 0.2)] = np.nan             # positions peu sûres retirées…
    for j in range(2):
        for c in range(2):
            x = w[:, j, c]; ok = np.isfinite(x)
            if ok.sum() > 2:
                w[:, j, c] = np.interp(np.arange(n), np.where(ok)[0], x[ok])   # …et trous bouchés
    with np.errstate(all='ignore'):
        v2 = np.linalg.norm(np.diff(w, axis=0, prepend=w[:1]), axis=2) / tronc  # (images, 2 poignets)
        v = np.nanmax(v2, axis=1)
    return (gaussian_filter1d(np.nan_to_num(v), 1.0),                         # = le signal du script 07
            gaussian_filter1d(np.nan_to_num(v2), 1.0, axis=0), tronc)


def impacts_sonores(t0, t1):
    """Instants des « pops » de balle entre t0 et t1 (copie du script 07)."""
    i, tl = video.localiser(t0)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', f'{tl:.3f}', '-i', video.fichiers[i], '-t', f'{t1 - t0:.3f}',
                                   '-vn', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'])
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    y = sosfiltfilt(butter(4, [1500, 7000], btype='band', fs=SR, output='sos'), x)   # garde 1,5-7 kHz
    n = len(y) // 80
    e = 20 * np.log10(np.sqrt((y[:n * 80].reshape(n, 80) ** 2).mean(1) + 1e-12))     # énergie (dB) toutes les 5 ms
    pk, _ = find_peaks(e - median_filter(e, size=200), height=6, distance=70, prominence=5)
    return t0 + pk * 0.005


def carre(x0, y0, x1, y1):
    """Rectangle (x0, y0) - (x1, y1) -> carré (x, y, côté) de même centre, 1,5 fois plus grand (marge pour la
    raquette), d'au moins 64 px, et gardé à l'intérieur de l'image 1920x1080."""
    cote = int(min(1080, max(64, 1.5 * max(x1 - x0, y1 - y0))))
    x = int(np.clip((x0 + x1) / 2 - cote / 2, 0, 1920 - cote))
    y = int(np.clip((y0 + y1) / 2 - cote / 2, 0, 1080 - cote))
    return x, y, cote


def cadre_mobile(kp):
    """Cadre MOBILE du clip zoom : un carré (x, y, côté) par image. Côté = CADRE_ZOOM x la taille du joueur
    (hauteur médiane de son squelette), le même sur les 26 images ; centre = milieu du squelette, lissé sur
    2 x LISSAGE_ZOOM + 1 images. Les images où le squelette a SAUTÉ sur une autre personne (à plus de SAUT_TAILLES
    tailles + SAUT_PX px de sa position à l'impact) et celles sans squelette sont ignorées : leur centre est
    interpolé entre les images voisines. Renvoie (liste des 26 carrés, nombre d'images où le squelette a sauté)."""
    centres, tailles = np.full((len(kp), 2), np.nan), np.full(len(kp), np.nan)
    for j, k in enumerate(kp):
        v = k[k[:, 2] > 0.3]
        if len(v) >= 5:
            centres[j] = (v[:, :2].min(0) + v[:, :2].max(0)) / 2
            tailles[j] = v[:, 1].max() - v[:, 1].min()
    ok = np.isfinite(tailles)
    if not ok.any():                                    # aucun squelette : carré au centre de l'image
        return [(960 - 128, 540 - 128, 256)] * len(kp), 0
    h = float(np.median(tailles[ok]))
    ref = min(np.where(ok)[0], key=lambda j: abs(j - AVANT))                 # image avec squelette la plus proche de l'impact
    loin = ok & (np.linalg.norm(centres - centres[ref], axis=1) > SAUT_TAILLES * h + SAUT_PX)
    ok &= ~loin
    idx = np.arange(len(kp))
    c = np.column_stack([np.interp(idx, idx[ok], centres[ok, d]) for d in range(2)])   # trous comblés
    lisse = np.array([c[max(0, j - LISSAGE_ZOOM):j + LISSAGE_ZOOM + 1].mean(0) for j in idx])
    cote = int(min(1080, max(64, CADRE_ZOOM * h)))
    return [(int(np.clip(cx - cote / 2, 0, 1920 - cote)), int(np.clip(cy - cote / 2, 0, 1080 - cote)), cote)
            for cx, cy in lisse], int(loin.sum())


def cadre_photo(kp, repli):
    """Carré pour les photos zoomées : centré sur le frappeur À L'IMPACT (même s'il court pendant le clip).
    Si l'image de l'impact n'a pas assez d'articulations sûres, on prend l'image la plus proche qui en a ;
    sinon le cadre du clip (repli)."""
    for d in sorted(range(-AVANT, APRES + 1), key=abs):                      # 0, -1, 1, -2, 2…
        k = kp[AVANT + d]
        v = k[k[:, 2] > 0.3]
        if len(v) >= 5:
            x0, y0 = v[:, :2].min(axis=0); x1, y1 = v[:, :2].max(axis=0)
            return carre(x0, y0, x1, y1)
    return repli


def dessiner(img, k, ech=1.0, dx=0.0, dy=0.0, ep=3):
    """Trace le squelette k sur img (comme le script 08) ; point affiché = (point - (dx, dy)) x ech."""
    if not np.isfinite(k[:, 0]).any():
        return
    p = lambda j: (int((k[j, 0] - dx) * ech), int((k[j, 1] - dy) * ech))
    for a, b in OS:
        if k[a, 2] > 0.3 and k[b, 2] > 0.3:             # seulement les articulations sûres
            cv2.line(img, p(a), p(b), ORANGE if a in (9, 10) or b in (9, 10) else JAUNE, ep, cv2.LINE_AA)
    for j in range(17):
        if k[j, 2] > 0.3:
            cv2.circle(img, p(j), ep + 1, (255, 255, 255), -1, cv2.LINE_AA)


def texte(img, t, xy, couleur, taille=1.0):
    (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, taille, 2)
    cv2.rectangle(img, (xy[0] - 8, xy[1] - h - 10), (xy[0] + w + 8, xy[1] + 10), (0, 0, 0), -1)
    cv2.putText(img, t, xy, cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, 2, cv2.LINE_AA)


def encoder(images, chemin, t0=None):
    """Images (BGR) -> fichier mp4 à FPS images/s (la cadence du match) ; si t0 est donné, on ajoute le son de la vidéo à partir de t0."""
    h, w = images[0].shape[:2]
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', f'{FPS:g}', '-i', '-']
    if t0 is not None:
        k, tl = video.localiser(t0)
        cmd += ['-ss', f'{max(0, tl):.3f}', '-t', f'{len(images) / FPS:.3f}', '-i', video.fichiers[k],
                '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-shortest']
    cmd += ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', str(chemin)]
    subprocess.run(cmd, input=b''.join(im.tobytes() for im in images), check=True)


# ------------------------------------------------------------------ squelettes et sons de chaque point
def charger_point(num):
    """Squelettes du point rangés par NUMÉRO D'IMAGE de la vidéo, et pops de balle de ses passages."""
    t_sq, kp_sq, _ = squelettes_du_point(num, tous_passages)
    d = {'t': t_sq, 'kp': kp_sq}
    numeros = numero_image(d['t'])                     # surtout pas np.round : voir numero_image dans commun.py
    par_image = {n: i for i, n in enumerate(numeros)}
    vals, nb = np.unique(numeros, return_counts=True)
    doublons = set(vals[nb > 1].tolist())               # numéros d'image portés par plusieurs squelettes
    pops = np.concatenate([impacts_sonores(p['debut'] - 0.5, p['fin'] + 0.3)
                           for p in tous_passages if p['point'] == num] or [np.array([])])
    return d['kp'], par_image, pops, doublons


def fenetre(KP, par_image, n0, n1, cote):
    """Squelettes du joueur `cote` des images n0 à n1 incluses (NaN là où il n'y a pas de squelette)."""
    w = np.full((n1 - n0 + 1, 17, 3), np.nan, np.float32)
    for j, n in enumerate(range(n0, n1 + 1)):
        if n in par_image:
            w[j] = KP[par_image[n], cote]
    return w


# ------------------------------------------------------------------ 0) désaccord IA/MCP par point (voir en haut)
ident_de = lambda f: f"frappe_{int(f['point']):03d}_{int(f['rang']):02d}"
predictions = lire_si_existe(RESULTATS / '11_classification' / 'predictions.csv')
ids_4_classes = {ident_de(f) for f in frappes if classe(f['type']) != 'Autre'}   # ce que le 11 prédit
ids_predits = {p['id'] for p in predictions}
desaccord = {}                                                   # point -> (frappes en désaccord, frappes prédites)
if not predictions:
    print('désaccord IA/MCP : pas de predictions.csv (lancer le 11 puis relancer le 09b) -> contrôle NON appliqué')
elif ids_predits != ids_4_classes:
    print(f'désaccord IA/MCP : predictions.csv ne correspond PAS au dataset ({len(ids_predits - ids_4_classes)} id(s) '
          f'en trop, {len(ids_4_classes - ids_predits)} manquant(s)) : le dataset a changé depuis le dernier 11 -> '
          f'contrôle NON appliqué (relancer 11 puis 09b)')
else:
    par_point = {}
    for p in predictions:
        par_point.setdefault(int(p['point']), []).append(p['classe_vraie'] != p['classe_predite'])
    desaccord = {n: (sum(v), len(v)) for n, v in par_point.items()
                 if len(v) >= MIN_FRAPPES_DESACCORD and sum(v) / len(v) > SEUIL_DESACCORD}
    print(f'désaccord IA/MCP : contrôle appliqué, {len(desaccord)} point(s) au-delà de {SEUIL_DESACCORD:.0%} : '
          + (', '.join(f'{n} ({d}/{k})' for n, (d, k) in sorted(desaccord.items())) if desaccord else 'aucun'))

# ------------------------------------------------------------------ une ligne (et 6 médias) par frappe
lignes, kp_court, kp_long_f, kp_long_a, temps_long = [], [], [], [], []
donnees_point = {}
for f in frappes:
    num, rang, c, ti = int(f['point']), int(f['rang']), int(f['cote']), float(f['t_impact_s'])
    if num not in donnees_point:
        donnees_point[num] = charger_point(num)
    KP, par_image, pops, doublons = donnees_point[num]
    pt = points[num]
    cp = pt['coups'][rang - 1]
    ident = f'frappe_{num:03d}_{rang:02d}'
    adversaire = JOUEURS['2' if cp['joueur'] == '1' else '1']

    # fenêtres de squelettes, repérées par le numéro d'image : longue (-30..+30) et courte (-15..+10)
    n_imp = numero_image(ti)
    collisions = doublons & set(range(n_imp - LONG, n_imp + LONG + 1))
    if collisions:                                                           # contrôle : un squelette en écraserait un autre
        print(f'  ⚠️ {ident} : {len(collisions)} numéro(s) d image portés par 2 squelettes, ex. {min(collisions)} '
              f'(problème de conversion temps -> numéro d image)')
    sq_f = fenetre(KP, par_image, n_imp - LONG, n_imp + LONG, c)            # frappeur, 61 images
    sq_a = fenetre(KP, par_image, n_imp - LONG, n_imp + LONG, 1 - c)        # adversaire, 61 images
    I = LONG                                                                 # indice de l'impact dans la fenêtre longue
    court = sq_f[I - AVANT:I + APRES + 1]                                    # 26 images, impact à l'indice 15
    kp_court.append(court); kp_long_f.append(sq_f); kp_long_a.append(sq_a)
    temps_long.append((np.arange(n_imp - LONG, n_imp + LONG + 1) / FPS).astype(np.float32))

    # position : pieds sur les images -15 à -5 (pieds au sol, repli si besoin), et -30 à -26 pour le déplacement
    p_f, images_pos_f = position_avant_impact(sq_f)
    p_a, images_pos_a = position_avant_impact(sq_a)
    p_avant, _ = position(sq_f[I - 30:I - 26 + 1])
    # plan de la caméra : la fenêtre des clips sort-elle de ce que le 06 a lu (changement de plan) ? l'image de
    # l'impact est-elle filmée par la caméra principale ? Sinon (gros plan, autre caméra, logo), le squelette n'est
    # pas dans le repère du court : on VIDE les positions (une case vide vaut mieux qu'une position fausse)
    siens = [p for p in tous_passages if p['point'] == num]
    plan_coupe = not any(p['debut'] - MARGE_06[0] <= (n_imp - AVANT) / FPS and (n_imp + APRES) / FPS <= p['fin'] + MARGE_06[1]
                         for p in siens)
    img_impact = video.image(n_imp / FPS)
    autre_plan = img_impact is None or float(vignette(img_impact) @ REF_CAMERA) < RESSEMBLANCE_MIN
    if autre_plan:
        p_f = p_a = p_avant = None
        images_pos_f = images_pos_a = "aucune (image de l'impact sur un autre plan)"
    fond_f, centre_f = ligne_fond_et_centre(p_f, c)
    fond_a, _ = ligne_fond_et_centre(p_a, 1 - c)
    depl = np.linalg.norm(p_f - p_avant) if p_f is not None and p_avant is not None else None

    # geste : vitesse du poignet le plus rapide (-5..+3) et hauteur de ce poignet à l'impact
    v, v2, tronc = vitesses_poignets(sq_f)
    b = bras(cp['nom'], cp['type'])                                        # MAINS / REVERS sont rangés par NOM
    vmax = haut = None
    if np.isfinite(tronc):
        j = I - 5 + int(np.argmax(v[I - 5:I + 3 + 1]))                       # image du pic de vitesse
        vmax = v[j] * FPS                                                    # tronc/image -> tronc/s
        poignets = [9, 10] if b == 'deux mains' else [9 + int(np.argmax(v2[j]))]   # 9 = gauche, 10 = droit
        k = sq_f[I]
        if (k[[5, 6] + poignets, 2] > 0.2).all():
            haut = (k[[5, 6], 1].mean() - k[poignets, 1].mean()) / tronc
    with np.errstate(all='ignore'):
        tailles = court[:, [15, 16], 1].mean(1) - court[:, 0, 1]
        tailles = tailles[(court[:, [0, 15, 16], 2] > 0.3).all(1)]
    taille = np.median(tailles) if len(tailles) else None

    # pourquoi vérifier cette frappe ? 1) ce qu'a signalé le 07 (on retrouve la raison avec ses propres règles)
    raisons = []
    du_point = sorted((g for g in toutes if int(g['point']) == num), key=lambda g: int(g['rang']))
    k_r = [int(g['rang']) for g in du_point].index(rang)
    if f.get('a_verifier') == 'oui':
        for a, b_, sens in ((du_point[k_r - 1] if k_r > 0 else None, f, 'précédent'),
                            (f, du_point[k_r + 1] if k_r + 1 < len(du_point) else None, 'suivant')):
            if a is None or b_ is None or a['balle'] == '1re (faute)':
                continue
            ecart = float(b_['t_impact_s']) - float(a['t_impact_s'])
            if not (ECART_MIN_RETOUR if a['type'] == 'Service' else ECART_MIN) <= ecart <= ECART_MAX:
                raisons.append(f'écart anormal avec le coup {sens} ({ecart:.2f} s)')
        if f['type'] != 'Service' and (float(f['score']) < SEUIL_FIABLE or f['image_valide'] != 'True'):
            raisons.append(f"signal du poignet faible (score {float(f['score']):.2f})")
        if f['type'] != 'Service' and f['recalage'] != 'son':
            raisons.append('pas de pop de raquette trouvé (07)')
        if f['position_plausible'] == 'non':
            raisons.append('frappeur à un endroit impossible (07)')
        if not raisons:
            raisons.append('signalée par le script 07')
    # 2) contrôle de vraisemblance : valeurs impossibles pour une frappe filmée par la caméra principale
    if taille is not None and taille > TAILLE_MAX_PX:
        raisons.append(f'gros plan (taille {taille:.0f} px)')
    if vmax is not None and vmax > VITESSE_MAX:
        raisons.append(f'vitesse du poignet {vmax:.0f} tronc/s')
    if p_f is not None and not X_MIN <= p_f[0] <= X_MAX:
        raisons.append(f'x = {p_f[0]:.1f} m hors du court')
    if p_f is not None and p_a is not None and (p_f[1] < LONGUEUR / 2) == (p_a[1] < LONGUEUR / 2):
        raisons.append(f'frappeur et adversaire du même côté (y {p_f[1]:.1f} et {p_a[1]:.1f} m)')
    if cp['type'] == 'Service' and p_f is not None and SERVICE_Y[0] < p_f[1] < SERVICE_Y[1]:
        raisons.append(f'serveur dans le court (y {p_f[1]:.1f} m)')
    # 3) désaccord IA/MCP du point (étape 0) : étiquettes du point sans doute décalées
    if num in desaccord:
        d, k = desaccord[num]
        raisons.append(f'désaccord IA/MCP du point : {d}/{k} ({d / k:.0%})')
    # 4) qualité du squelette et du plan (retours de l'encadrant : photos / vidéos pas correctes)
    avec_sq = np.isfinite(court[:, 0, 0])
    manquantes = int((~(court[AVANT, :, 2] >= 0.3)).sum())
    cadres, sauts = cadre_mobile(court)                                      # clip zoom : un carré par image
    if sauts:
        raisons.append(f'squelette sur une autre personne ({sauts} images)')
    if manquantes == 17:
        raisons.append("pas de squelette à l'impact")
    elif manquantes >= ARTICULATIONS_MAX:
        raisons.append(f"squelette incomplet à l'impact ({manquantes} articulations manquantes)")
    if (~avec_sq).sum() >= IMAGES_SANS_SQ_MAX:
        raisons.append(f'{int((~avec_sq).sum())} images sans squelette sur 26')
    if autre_plan:
        raisons.append("image de l'impact sur un autre plan caméra (positions vidées)")
    elif plan_coupe:
        raisons.append('changement de plan dans la fenêtre du clip')
    verifie = ' + '.join(x for x, ok in (('étiquette OK', ident in etiquette_ok),
                                          ('impact mesuré', ident in impact_mesure)) if ok)

    # qualité
    conf = court[avec_sq][:, :, 2].mean() if avec_sq.any() else None
    ecart_son = pops[np.argmin(np.abs(pops - ti))] - ti if len(pops) else None

    # écarts avec les frappes voisines du même point (toutes celles placées par le 07)
    t_point = sorted(float(g['t_impact_s']) for g in toutes if int(g['point']) == num)
    k_t = t_point.index(ti)
    prec = ti - t_point[k_t - 1] if k_t > 0 else None
    suiv = t_point[k_t + 1] - ti if k_t + 1 < len(t_point) else None

    x_v, y_v, cote_v = cadres[AVANT]                                         # clip zoom : son carré à l'impact
    x_p, y_p, cote_p = cadre_photo(court, (x_v, y_v, cote_v))                # photos : cadre centré à l'impact
    fichiers = {'photo_zoom': f"{DOSSIERS['images']}/{ident}_zoom.jpg",
                'photo_zoom_squelette': f"{DOSSIERS['images']}/{ident}_zoom_squelette.jpg",
                'photo_plan': f"{DOSSIERS['images']}/{ident}_plan.jpg",
                'video_brute': f"{DOSSIERS['brut']}/{ident}_brut.mp4",
                'video_squelette': f"{DOSSIERS['annote']}/{ident}_annote.mp4",
                'video_zoom': f"{DOSSIERS['zoom']}/{ident}_zoom.mp4"}
    code_point = pt['code_2e'] if cp['balle'] == '2e' else pt['code_1re']
    # score lisible, tout dans l'ordre joueur 1 - joueur 2 (pt['pts'] est déjà remis dans cet ordre par le 02)
    score = (f"set {pt['sets_termines'] + 1} · jeux {pt['jeux'][0]}-{pt['jeux'][1]} · "
             f"points {pt['pts'][0]}-{pt['pts'][1]} · service {JOUEURS[pt['serveur']]}")
    # UNE ligne avec toutes les colonnes des 2 fichiers ; le tri entre les 2 fichiers se fait à l'écriture
    lignes.append({
        # annotations.csv
        'id': ident, 'point': num, 'coup': f"{rang} sur {len(pt['coups'])}", 'rang_coup': rang,
        'joueur': cp['nom'], 'adversaire': adversaire,
        't_impact_s': ti, 't_impact_video_hms': hms(ti),
        'type_coup': cp['type'], 'classe': classe(cp['type']), 'direction': cp['direction'],
        'profondeur': cp['profondeur'], 'issue': issue(cp), 'balle': cp['balle'], 'score': score,
        'frappeur_est_serveur': 'oui' if cp['joueur'] == pt['serveur'] else 'non', 'balle_de_break': balle_de_break(pt),
        'x_m': arrondi(p_f[0]) if p_f is not None else '', 'y_m': arrondi(p_f[1]) if p_f is not None else '',
        'dist_ligne_fond_m': arrondi(fond_f),
        'adversaire_x_m': arrondi(p_a[0]) if p_a is not None else '',
        'adversaire_y_m': arrondi(p_a[1]) if p_a is not None else '',
        'vitesse_poignet_tronc_par_s': arrondi(vmax), 'hauteur_poignet_tronc': arrondi(haut),
        'taille_joueur_px': '' if taille is None else int(round(taille)),     # entier : 178, pas 178.0
        'point_fiable': f['point_fiable'], 'a_verifier': 'oui' if raisons else 'non',
        'raison_a_verifier': ' + '.join(raisons),
        'confiance_squelette_0a1': arrondi(conf),
        **fichiers, 'verifie_a_la_main': verifie,
        # details_techniques.csv
        'cote_image': 'bas' if c == 0 else 'haut', 'image_impact_num': n_imp,
        'ecart_coup_precedent_s': arrondi(prec), 'ecart_coup_suivant_s': arrondi(suiv),
        'set': pt['sets_termines'] + 1, 'jeux_j1_j2': f"{pt['jeux'][0]}-{pt['jeux'][1]}",
        'score_jeu_serveur_dabord': pt['score_serveur'], 'serveur': JOUEURS[pt['serveur']],
        'nb_coups_point': len(pt['coups']), 'dernier_coup': 'oui' if rang == len(pt['coups']) else 'non',
        'gagnant_point': JOUEURS[pt['gagnant']],
        'faute': cp['faute'], 'filet_touche': 'oui' if ';' in cp['code'] else 'non',
        'code_mcp_coup': cp['code'], 'code_mcp_point': code_point,
        'decalage_centre_m': arrondi(centre_f), 'deplacement_avant_m': arrondi(depl),
        'adversaire_dist_ligne_fond_m': arrondi(fond_a),
        'position_images': images_pos_f, 'adversaire_position_images': images_pos_a, 'bras_frappe': b,
        'son_detecte': 'oui' if ecart_son is not None and abs(ecart_son) <= 0.12 else 'non',
        'ecart_son_s': arrondi(ecart_son, 3), 'score_detection': f['score'],
        'articulations_manquantes_nb': manquantes, 'images_squelette_manquantes_nb': int((~avec_sq).sum()),
        'cadre_photo_px': f'{x_p},{y_p},{cote_p}', 'cadre_video_px': f'{x_v},{y_v},{cote_v}'})

    # ---- les 6 médias : seuls ceux qui MANQUENT sont faits (on peut arrêter et relancer ; pour refaire un type de
    #      média, par exemple les clips zoom, il suffit d'effacer son dossier)
    manque = {nom for nom, chemin in fichiers.items() if not (sortie / chemin).exists()}
    if not manque:
        continue
    t0 = (n_imp - AVANT) / FPS                                               # 1re image de la fenêtre
    images = [img for _, img in video.lire(t0, t0 + (AVANT + APRES + 1) / FPS)][:AVANT + APRES + 1]
    if len(images) < AVANT + APRES + 1:
        print(f'  attention : {ident} : seulement {len(images)} images lues, médias non créés')
        continue
    if 'video_brute' in manque:
        encoder(images, sortie / fichiers['video_brute'], t0)
    if 'video_squelette' in manque:
        annotees = []
        for j, im in enumerate(images):
            a = im.copy()
            dessiner(a, court[j])
            texte(a, f"{ident} - {cp['nom']} - {cp['type']}", (24, 50), (0, 255, 255))
            texte(a, f'image {j + 1}/{len(images)}', (24, 1050), (255, 255, 255), 0.8)
            if j == AVANT:
                texte(a, 'IMPACT', (24, 110), ROUGE, 1.4)
            annotees.append(a)
        encoder(annotees, sortie / fichiers['video_squelette'], t0)
    if 'video_zoom' in manque:                                               # clip zoom : cadre MOBILE, image par image
        zooms = [cv2.resize(im[y:y + cote, x:x + cote], (ZOOM, ZOOM), interpolation=cv2.INTER_CUBIC)
                 for im, (x, y, cote) in zip(images, cadres)]
        encoder(zooms, sortie / fichiers['video_zoom'])
    photo = cv2.resize(images[AVANT][y_p:y_p + cote_p, x_p:x_p + cote_p], (ZOOM, ZOOM),
                       interpolation=cv2.INTER_CUBIC)                        # photo zoomée (cadre centré à l'impact)
    if 'photo_plan' in manque:
        cv2.imwrite(str(sortie / fichiers['photo_plan']), images[AVANT], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if 'photo_zoom' in manque:
        cv2.imwrite(str(sortie / fichiers['photo_zoom']), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if 'photo_zoom_squelette' in manque:
        zoom_sq = photo.copy()
        dessiner(zoom_sq, court[AVANT], ZOOM / cote_p, x_p, y_p, ep=1)
        cv2.imwrite(str(sortie / fichiers['photo_zoom_squelette']), zoom_sq, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  {ident} : {len(manque)} média(s) créé(s) ({', '.join(sorted(manque))})")

if not lignes:
    raise SystemExit('Aucune frappe à mettre dans le dataset (vérifier 07_frappes.csv et GARDER_DOUTEUX).')

# ------------------------------------------------------------------ écriture des fichiers
par_fichier = {fic: [c[1] for c in COLONNES if c[0] == fic] for fic in (A, D)}
noms = list(dict.fromkeys(par_fichier[A] + par_fichier[D]))                # toutes les colonnes, id une seule fois
assert all(set(l) == set(noms) for l in lignes), 'colonnes calculées différentes de COLONNES'
for fic, champs in par_fichier.items():                                    # utf-8-sig : accents OK dans Excel
    with open(sortie / fic, 'w', newline='', encoding='utf-8-sig') as fh:
        wr = csv.DictWriter(fh, fieldnames=champs, delimiter=';', extrasaction='ignore')
        wr.writeheader(); wr.writerows(lignes)

with open(sortie / 'dictionnaire_donnees.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    wr = csv.writer(fh, delimiter=';')
    wr.writerow(['fichier', 'colonne', 'groupe', 'unite', 'calcul', 'fiabilite'])
    wr.writerows(COLONNES)

# annotations.xlsx : le MÊME contenu que annotations.csv, pour les tableurs (Excel, Numbers). Dans un CSV, un tableur
# français lit « 0.82 » comme du texte (voire « 1.5 » comme le 1er mai) ; dans un xlsx, chaque case a son type.
# Le CSV reste la référence pour Python. En plus : 1re ligne figée, filtres, couleur d'en-tête par groupe, médias en
# liens cliquables (chemins RELATIFS : ils marchent encore si on copie le dossier ailleurs), 2e onglet = dictionnaire.
COULEURS = {'repere': 'D9D9D9', 'qui': 'FCE4D6', 'dans le point': 'FFF2CC', 'le coup': 'E2EFDA',
            'position': 'DDEBF7', 'geste': 'EDE2F6', 'fiabilite': 'F8CBAD', 'fichiers': 'D0CECE'}
LARGEUR_MAX, LARGEUR_RAISON = 30, 55                 # largeur des colonnes (en caractères)


def case(v):
    """Valeur pour une case xlsx : nombre -> nombre (pas du texte), vide -> case vide."""
    if isinstance(v, (np.integer, np.floating)):
        v = v.item()
    return None if v == '' else v


classeur = Workbook()
feuille = classeur.active
feuille.title = 'annotations'
cols_a = [c for c in COLONNES if c[0] == A]
for j, (_, nom, groupe, *_reste) in enumerate(cols_a, start=1):
    c = feuille.cell(row=1, column=j, value=nom)
    c.font = Font(bold=True)
    c.fill = PatternFill('solid', fgColor=COULEURS.get(groupe, 'FFFFFF'))
for i, l in enumerate(lignes, start=2):
    for j, (_, nom, groupe, *_reste) in enumerate(cols_a, start=1):
        c = feuille.cell(row=i, column=j, value=case(l[nom]))
        if groupe == 'fichiers' and l[nom]:
            c.hyperlink = l[nom]                       # chemin relatif au dossier de annotations.xlsx
            c.style = 'Hyperlink'
        elif nom == 'raison_a_verifier':
            c.alignment = Alignment(wrap_text=True, vertical='top')
for j, (_, nom, *_reste) in enumerate(cols_a, start=1):
    longueur = max([len(nom)] + [len(str(l[nom])) for l in lignes[:300]])
    feuille.column_dimensions[get_column_letter(j)].width = (LARGEUR_RAISON if nom == 'raison_a_verifier'
                                                             else min(longueur + 2, LARGEUR_MAX))
feuille.freeze_panes = 'A2'                            # 1re ligne figée
feuille.auto_filter.ref = feuille.dimensions           # filtres automatiques
dico = classeur.create_sheet('dictionnaire')
dico.append(['fichier', 'colonne', 'groupe', 'unite', 'calcul', 'fiabilite'])
for ligne in COLONNES:
    dico.append(list(ligne))
for j, largeur in enumerate([22, 30, 14, 18, 90, 28], start=1):
    dico.column_dimensions[get_column_letter(j)].width = largeur
for rangee in dico.iter_rows(min_row=2):
    rangee[4].alignment = Alignment(wrap_text=True, vertical='top')
for c in dico[1]:
    c.font = Font(bold=True)
dico.freeze_panes = 'A2'
classeur.save(sortie / 'annotations.xlsx')

ids = np.array([l['id'] for l in lignes])
np.savez_compressed(sortie / 'keypoints.npz', ids=ids, keypoints=np.array(kp_court))
np.savez_compressed(sortie / 'keypoints_long.npz', ids=ids, frappeur=np.array(kp_long_f),
                    adversaire=np.array(kp_long_a), temps=np.array(temps_long), indice_impact=LONG)

# une ligne par point (tous les points placés par le 07, même ceux exclus du dataset)
with open(sortie / 'points.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    champs = ['point', 'set', 'jeux_j1_j2', 'score_jeu_serveur_dabord', 'serveur', 'gagnant_point', 'balle_de_break',
              'changements_de_cote', 'nb_coups_mcp', 'nb_frappes_placees', 'nb_frappes_dataset', 'point_fiable',
              'debut_s', 'fin_s', 'debut_video', 'code_1re', 'code_2e']
    wr = csv.DictWriter(fh, fieldnames=champs, delimiter=';'); wr.writeheader()
    for num in sorted({int(g['point']) for g in toutes}):
        pt, pas = points[num], [p for p in tous_passages if p['point'] == num]
        placees = [g for g in toutes if int(g['point']) == num]
        wr.writerow({'point': num, 'set': pt['sets_termines'] + 1, 'jeux_j1_j2': f"{pt['jeux'][0]}-{pt['jeux'][1]}",
                     'score_jeu_serveur_dabord': pt['score_serveur'], 'serveur': JOUEURS[pt['serveur']],
                     'gagnant_point': JOUEURS[pt['gagnant']], 'balle_de_break': balle_de_break(pt),
                     'changements_de_cote': pt['changements_de_cote'], 'nb_coups_mcp': len(pt['coups']),
                     'nb_frappes_placees': len(placees), 'nb_frappes_dataset': sum(l['point'] == num for l in lignes),
                     'point_fiable': placees[0]['point_fiable'], 'debut_s': pas[0]['debut'], 'fin_s': pas[-1]['fin'],
                     'debut_video': hms(pas[0]['debut']), 'code_1re': pt['code_1re'], 'code_2e': pt['code_2e']})

LISEZMOI = f"""# Dataset de frappes – {REGLAGE['TITRE']}

Produit par `scripts_analyse_match/09b_dataset_complet.py` (projet PAM « IA pour le tennis », ECAM).
Une frappe = une ligne, repérée par l'identifiant **`frappe_PPP_CC`**
(PPP = numéro du point dans le Match Charting Project, CC = rang du coup dans le point). Cet identifiant
se retrouve dans les 2 fichiers CSV, dans le nom de tous les fichiers de la frappe et dans les `ids` des `.npz`.

## Par où commencer
1. Ouvrir **`annotations.csv`** ({len(par_fichier[A])} colonnes) : qui frappe, quel coup, le score, la position,
   et les chemins des photos et vidéos de la frappe. C'est suffisant pour la plupart des usages.
2. Pour aller plus loin, **`details_techniques.csv`** ({len(par_fichier[D])} colonnes, même `id`) : codes MCP bruts,
   contrôles de qualité, numéros d'image, cadre du zoom…
3. **`dictionnaire_donnees.csv`** explique chaque colonne des 2 fichiers (unité, calcul, fiabilité).

**L'unité est dans le nom de la colonne** : `_s` secondes, `_m` mètres, `_px` pixels, `_tronc` tailles de tronc
(épaules -> hanches, pour comparer un joueur proche et un joueur lointain), `_tronc_par_s`, `_0a1` valeur de 0 à 1,
`_nb` nombre, `_hms` heures:minutes:secondes. Sans suffixe : un texte, un numéro ou oui/non.

## Contenu

| Fichier / dossier | Contenu |
|---|---|
| `annotations.csv` | une ligne par frappe, l'essentiel, séparateur `;`, encodage UTF-8 (s'ouvre dans Excel) |
| `details_techniques.csv` | une ligne par frappe, toutes les autres colonnes (même `id`, même ordre de lignes) |
| `annotations.xlsx` | le même contenu que `annotations.csv`, pour Excel ou Numbers : nombres lus comme des nombres (un tableur français lit mal les nombres à point d'un CSV), en-têtes colorés par groupe, filtres, médias en liens cliquables ; 2e onglet = dictionnaire. Pour Python, utiliser le CSV |
| `dictionnaire_donnees.csv` | une ligne par colonne des 2 fichiers : fichier, groupe, unité, calcul, fiabilité |
| `points.csv` | une ligne par point : score, serveur, gagnant, codes MCP, nombre de frappes placées |
| `clips_bruts/` | `frappe_PPP_CC_brut.mp4` : 1920x1080, 25 images/s, avec le son, sans dessin |
| `clips_annotes/` | `frappe_PPP_CC_annote.mp4` : même clip + squelette du frappeur, identifiant, joueur, coup, IMPACT |
| `clips_zoom/` | `frappe_PPP_CC_zoom.mp4` : 256x256 sur le frappeur, cadre mobile qui le suit, sans dessin ni son |
| `images_impact/` | `_plan.jpg` (1920x1080), `_zoom.jpg` et `_zoom_squelette.jpg` (256x256) : l'image de l'impact |
| `keypoints.npz` | `ids` (N), `keypoints` (N, 26, 17, 3) : squelette du frappeur sur la fenêtre des clips |
| `keypoints_long.npz` | `ids`, `frappeur` et `adversaire` (N, 61, 17, 3), `temps` (N, 61) en s, `indice_impact` = 30 |

## Ouvrir le dataset dans un tableur
Ouvrir **`annotations.xlsx`** (et non le CSV : un tableur français lit mal les nombres à point d'un CSV,
« 0.82 » devient du texte et « 1.5 » peut devenir le 1er mai). Le fichier doit rester dans ce dossier,
à côté de `clips_bruts/`, `clips_annotes/`, `clips_zoom/` et `images_impact/`.
- **Excel** : tout est prêt. Les liens des colonnes de médias sont cliquables (chemins relatifs : ils marchent
  encore si on copie le dossier entier ailleurs), la ligne d'en-tête est figée et les filtres sont en place.
- **Numbers** : activer la ligne d'en-tête (menu **Tableau → Rangs d'en-tête → 1**), sinon les titres sont
  triés avec les données. Les liens ne s'ouvrent pas dans Numbers : ouvrir les médias depuis le Finder avec le
  chemin donné dans la colonne (ex. `clips_bruts/frappe_018_03_brut.mp4`).

## La fenêtre d'impact
Tous les clips et `keypoints.npz` couvrent **exactement 26 images** (1,04 s) : 15 avant l'impact, 10 après.
**L'impact est la 16e image** (indice 15 en Python). La 1re image du clip est l'image `image_impact_num - 15`
de la vidéo. `keypoints_long.npz` va de -30 à +30 images (impact à l'indice 30).
Le squelette d'indice j de `keypoints.npz` correspond donc à l'image j des clips.

## Squelettes
17 articulations au format COCO, chacune `[x, y, confiance]`, x et y en **pixels de l'image 1920x1080** :
0 nez · 1-2 yeux · 3-4 oreilles · 5-6 épaules · 7-8 coudes · 9-10 poignets · 11-12 hanches · 13-14 genoux ·
15-16 chevilles (numéros impairs = côté gauche du joueur). **NaN** = pas de squelette sur cette image.
Pour les images zoomées : point du zoom = (point de l'image - (x, y)) x 256 / côté, avec « x,y,côté » donné par
`cadre_photo_px` pour les photos (carré centré sur le frappeur à l'impact) et par `cadre_video_px` pour le clip zoom
(carré à l'image de l'impact : le cadre du clip est mobile, il suit le joueur, donc ce carré ne vaut que pour
l'image 16 du clip zoom). Ces deux colonnes
sont dans `details_techniques.csv`.

## Repère du court (colonnes en mètres)
x de 0 à 10,97 m (0 = couloir de gauche de l'image), y de 0 (ligne de fond du bas de l'image) à 23,77 m.
`dist_ligne_fond_m` et `decalage_centre_m` sont exprimés du point de vue du joueur (sa ligne de fond, sa droite).

## Le score
`score` (annotations.csv) est toujours écrit dans l'ordre {J1}–{J2}, avec le serveur nommé :
« set 1 · jeux 2-0 · points 30-40 · service {J1} ». Attention : dans `details_techniques.csv`,
`score_jeu_serveur_dabord` suit la convention du MCP (serveur d'abord).

## Limites à connaître
- **Temps** : l'instant de l'impact est le pop de la raquette le plus proche du pic de vitesse du poignet
  (script 07). Mesuré à la main sur le point 18 : la plupart des frappes sont à ± 1 image, mais quelques-unes
  restent fausses de plusieurs images (mauvais pop choisi). Les frappes `a_verifier = oui` sont suspectes :
  écart anormal avec leur voisine ou signal faible (script 07 : la frappe a pu être placée sur le mauvais geste,
  voire hors du clip), ou valeur impossible (gros plan, vitesse du poignet aberrante, joueur hors du court, les
  deux joueurs du même côté, serveur dans le court). La colonne `raison_a_verifier` dit pourquoi.
  Sur un échantillon de 20 frappes « écart anormal » vérifiées à l'oeil, environ 40 % des mesurables ont un impact
  décalé de plus de 2 images : ne pas se fier à l'image 16 des clips pour ces frappes.
- **Squelette et plan caméra** : le squelette peut sauter sur une autre personne (arbitre de chaise), manquer à
  l'impact (bras tendu, flou) ou manquer au début d'un 1er service (le plan large n'arrive qu'au dernier moment).
  Ces frappes sont en `a_verifier`. Si l'image de l'impact n'est pas filmée par la caméra principale, les positions
  en mètres sont vides.
- **Labels** : les labels de coup viennent du MCP (saisis à la main par des bénévoles) ; c'est le script 07
  qui les associe aux instants. Un point « non fiable » peut avoir des frappes décalées.
  La colonne `verifie_a_la_main` (groupe fiabilité de `annotations.csv`) indique les contrôles déjà faits
  (« étiquette OK », « impact mesuré ») ; vide = pas encore vérifiée sur la vidéo `video_squelette`.
- **Squelettes en 2D** : le joueur du haut fait environ 80 px de haut ; ses articulations sont moins précises,
  et l'estimateur (YOLO) peut inverser gauche et droite quand il est face à la caméra.
- **Angles articulaires exclus** : l'angle du coude, la rotation des épaules et la flexion des genoux sont
  calculables à partir des squelettes de `keypoints.npz`, mais ont été **volontairement exclus** des CSV :
  mesurés dans l'image (en 2D), ils dépendent de l'orientation du joueur par rapport à la caméra (un bras
  tendu vers la caméra paraît plié) et sont trop imprécis pour être utilisés tels quels.
- **Bras de frappe** : déduit des réglages `MAINS` et `REVERS` de `commun.py`, pas mesuré.
- **Vitesse du poignet** : à 25 images/s le poignet est flou et souvent perdu à l'impact ; c'est une vitesse
  sous-estimée, utile pour comparer des frappes entre elles, pas une vitesse réelle.
- **Positions** : milieu des chevilles sur les images -15 à -5 (pieds au sol), converti par homographie ;
  quelques dizaines de cm d'erreur pour le joueur du haut. Cases vides quand les pieds ne sont pas visibles.

## Charger le dataset en Python
```python
import numpy as np, pandas as pd
annotations = pd.read_csv('annotations.csv', sep=';')
details = pd.read_csv('details_techniques.csv', sep=';')
df = annotations.merge(details, on='id')         # les 2 fichiers réunis : une ligne par frappe
kp = np.load('keypoints.npz')
assert (kp['ids'] == df['id'].values).all()      # même ordre de lignes
X = kp['keypoints']                              # (N, 26, 17, 3)
```
Pour entraîner un modèle, séparer les frappes **par point** (colonne `point`, ex. `GroupKFold`) : deux
frappes d'un même point se ressemblent trop pour être l'une dans l'entraînement et l'autre dans le test.
"""
(sortie / 'LISEZMOI.md').write_text(LISEZMOI, encoding='utf-8')

# ------------------------------------------------------------------ résumé pour vérifier
print(f"\n{len(lignes)} frappes sur {len({l['point'] for l in lignes})} point(s) -> {sortie}")
print(f"  annotations.csv : {len(par_fichier[A])} colonnes ; details_techniques.csv : {len(par_fichier[D])} colonnes ; "
      f"dictionnaire : {len(COLONNES)} lignes")
vides = {n: sum(l[n] == '' for l in lignes) for n in noms if n not in ('verifie_a_la_main', 'raison_a_verifier')}
vides = {n: v for n, v in vides.items() if v}
print('cases vides par colonne : ' + (', '.join(f'{n} {v}' for n, v in vides.items()) if vides else 'aucune'))
signalees_07 = sum(f.get('a_verifier') == 'oui' for f in frappes)
print(f"a_verifier = oui : {sum(l['a_verifier'] == 'oui' for l in lignes)} frappes ({signalees_07} signalées par le 07, "
      f"{sum(l['a_verifier'] == 'oui' for l, f in zip(lignes, frappes) if f.get('a_verifier') != 'oui')} en plus "
      f"par les contrôles du 09b : vraisemblance, désaccord IA/MCP) ; verifie_a_la_main rempli : {sum(l['verifie_a_la_main'] != '' for l in lignes)}")
print(f"son détecté : {sum(l['son_detecte'] == 'oui' for l in lignes)}/{len(lignes)} ; "
      f"images de squelette manquantes (total) : {sum(l['images_squelette_manquantes_nb'] for l in lignes)}")
