"""ÉTAPE 10 – La vidéo résumée : le match de 3 h 45 réduit aux seuls moments des frappes.

Deux vidéos :
  1. 10_match_resume.mp4 – la vidéo d'origine, avec le son, en ne gardant que AVANT s avant et APRES s après
     chaque frappe (réglages dans commun.py). Deux frappes proches sont réunies en un seul extrait : un
     échange reste d'un seul tenant, et tout ce qui n'est pas du jeu (pauses, ralentis, public) disparaît.
  2. 10_match_squelettes.mp4 – les vidéos par point du script 08 (squelettes + zoom) mises bout à bout.

Comment : on calcule la liste des extraits [début, fin] ; ffmpeg coupe chaque extrait (réencodé en 1280x720
pour une coupe à l'image près), puis les recolle sans réencoder (« concat »).
Résultat : resultats/10_match_resume.mp4, resultats/10_match_squelettes.mp4, resultats/10_extraits.csv
"""
import csv
import subprocess

from commun import APRES, AVANT, RESULTATS, Video

video = Video()
frappes = sorted(csv.DictReader(open(RESULTATS / '07_frappes.csv', encoding='utf-8-sig'), delimiter=';'),
                 key=lambda f: float(f['t_impact_s']))

# 1) extraits : une fenêtre autour de chaque frappe, fenêtres qui se touchent réunies
extraits = []
for f in frappes:
    d, fin = float(f['t_impact_s']) - AVANT, float(f['t_impact_s']) + APRES
    if extraits and d <= extraits[-1][1] + 0.3:              # chevauche (ou presque) l'extrait précédent
        extraits[-1][1] = max(extraits[-1][1], fin)
    else:
        extraits.append([max(0.0, d), fin])
duree = sum(b - a for a, b in extraits)
with open(RESULTATS / '10_extraits.csv', 'w', newline='') as fh:
    w = csv.writer(fh, delimiter=';'); w.writerow(['debut_s', 'fin_s']); w.writerows([[round(a, 2), round(b, 2)] for a, b in extraits])
print(f'{len(frappes)} frappes -> {len(extraits)} extraits, {duree / 60:.1f} min au lieu de {sum(video.durees) / 60:.0f} min')

# 2) découpe de chaque extrait puis assemblage
tmp = RESULTATS / '_extraits'
tmp.mkdir(exist_ok=True)
noms = []
for n, (a, b) in enumerate(extraits):
    out = tmp / f'{n:05d}.mp4'
    i, tl = video.localiser(a)
    if i < len(video.fichiers) - 1 and tl + (b - a) > video.durees[i]:
        b = a + video.durees[i] - tl                          # (on ne déborde pas sur le morceau suivant)
    if not out.exists():
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{tl:.3f}', '-i', video.fichiers[i], '-t', f'{b - a:.3f}',
                        '-vf', 'scale=1280:720', '-r', '25', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24',
                        '-c:a', 'aac', '-ar', '44100', '-ac', '2', str(out)], check=True)
    noms.append(out)
    if (n + 1) % 50 == 0:
        print(f'{n + 1}/{len(extraits)} extraits')
liste = tmp / 'liste.txt'
liste.write_text(''.join(f"file '{p.name}'\n" for p in noms))
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(liste), '-c', 'copy',
                str(RESULTATS / '10_match_resume.mp4')], check=True)
for p in noms + [liste]:
    p.unlink()
tmp.rmdir()
print('-> resultats/10_match_resume.mp4')

# 3) vidéos avec squelettes du script 08, bout à bout
videos = sorted((RESULTATS / '08_videos_points').glob('point_*.mp4'))
if videos:
    liste = RESULTATS / '08_videos_points' / 'liste.txt'
    liste.write_text(''.join(f"file '{p.name}'\n" for p in videos))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(liste), '-c', 'copy',
                    str(RESULTATS / '10_match_squelettes.mp4')], check=True)
    liste.unlink()
    print(f'-> resultats/10_match_squelettes.mp4 ({len(videos)} points)')
