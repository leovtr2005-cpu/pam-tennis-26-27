"""ÉTAPE 1 – Télécharger la vidéo du match depuis YouTube et la couper en morceaux de 10 min.

Pourquoi des morceaux : un fichier de 3 h 45 (≈ 3,5 Go) est lourd à manipuler ; des morceaux de 10 min
se lisent plus vite et un morceau abîmé ne fait pas tout perdre. Les scripts suivants voient quand même
les 23 morceaux comme un seul film (classe Video de commun.py).

Outils : yt-dlp (téléchargement YouTube) et ffmpeg (découpage sans réencodage, donc rapide).
Si les fichiers match_000.mp4… existent déjà dans 2_Video_match, ce script ne fait rien.
Résultat : 2_Video_match/match_000.mp4 … match_022.mp4
"""
import glob
import subprocess

from commun import DOSSIER_VIDEO, URL_YOUTUBE

DOSSIER_VIDEO.mkdir(parents=True, exist_ok=True)
if glob.glob(str(DOSSIER_VIDEO / 'match_*.mp4')):
    print(f'La vidéo est déjà là ({DOSSIER_VIDEO}) : rien à faire.')
    raise SystemExit

complet = DOSSIER_VIDEO / 'match_complet.mp4'
if not complet.exists():
    # 1) téléchargement : meilleure vidéo en 1080p maximum + meilleur son, réunis en un .mp4
    subprocess.run(['yt-dlp', '-f', 'bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]',
                    '--merge-output-format', 'mp4', '-o', str(complet), URL_YOUTUBE], check=True)

# 2) découpage en morceaux de 600 s : -c copy recopie les images sans les réencoder (quelques secondes) ;
#    la coupe se fait sur l'image clé la plus proche, d'où des morceaux de 600 à 605 s.
subprocess.run(['ffmpeg', '-v', 'error', '-i', str(complet), '-c', 'copy', '-map', '0',
                '-f', 'segment', '-segment_time', '600', '-reset_timestamps', '1',
                str(DOSSIER_VIDEO / 'match_%03d.mp4')], check=True)
print(f"{len(glob.glob(str(DOSSIER_VIDEO / 'match_*.mp4')))} morceaux créés dans {DOSSIER_VIDEO}")
print('Tu peux supprimer match_complet.mp4 pour gagner 3,5 Go.')
