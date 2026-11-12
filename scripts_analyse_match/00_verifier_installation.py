"""ÉTAPE 0 – Vérifier que tout est installé avant de commencer.

Lance ce script en premier : il dit ce qui manque et comment l'installer.
"""
import importlib
import shutil

ok = True
for module, paquet in [('numpy', 'numpy'), ('scipy', 'scipy'), ('cv2', 'opencv-python'), ('pytesseract', 'pytesseract'),
                       ('ultralytics', 'ultralytics'), ('matplotlib', 'matplotlib'), ('yt_dlp', 'yt-dlp')]:
    try:
        importlib.import_module(module)
        print(f'  OK   {paquet}')
    except ImportError:
        ok = False
        print(f'  MANQUE {paquet}  ->  pip install {paquet}')

for prog, aide in [('ffmpeg', 'winget install Gyan.FFmpeg   (puis fermer et rouvrir VS Code)'),
                   ('ffprobe', 'installé avec ffmpeg'),
                   ('tesseract', 'winget install UB-Mannheim.TesseractOCR  (ou régler le chemin dans 04_…py)'),
                   ('yt-dlp', 'pip install yt-dlp')]:
    if shutil.which(prog):
        print(f'  OK   {prog}')
    else:
        ok = False
        print(f'  MANQUE {prog}  ->  {aide}')

from commun import DOSSIER_VIDEO
import glob
n = len(glob.glob(str(DOSSIER_VIDEO / 'match_*.mp4')))
print(f'\nVidéo : {n} morceau(x) trouvé(s) dans {DOSSIER_VIDEO}' + ('' if n else '  ->  lancer 01_telecharger_video.py'))
print('\nTout est prêt.' if ok else '\nInstalle ce qui manque puis relance ce script.')
