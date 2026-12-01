#!/bin/zsh
# CHAÎNE DU MATCH COMPLET : attend la fin du 06, contrôle le suivi des joueurs (barrière), puis
# 07 -> (barrière ordre des coups) -> 09b -> 11 -> 09b -> 11 -> stabilité du 11 (10 graines) -> 09c.
# Lancement (depuis scripts_analyse_match) : caffeinate -is zsh controles/chaine_match_complet.sh &
# Autre match : PAM_MATCH=<match> caffeinate -is zsh controles/chaine_match_complet.sh &
# Journal : resultats/<match>/log_chaine_match_complet.txt
#   ARRÊT si : un joueur du fond est « au bord du court » > 5 % du temps, ou un point n'a pas de squelettes
#   (voir controles/controle_suivi.py --barriere) ; squelette trouvé < 70 % : simple avertissement dans le journal.

cd "$(dirname "$0")/.."                                    # dossier scripts_analyse_match
source .venv/bin/activate
export PATH=/opt/homebrew/bin:$PATH                        # ffmpeg
R=$(python3 -c "from commun import RESULTATS; print(RESULTATS)")   # resultats/<match> (match choisi par PAM_MATCH)
LOG=$R/log_chaine_match_complet.txt
echo "=== chaîne lancée $(date) : attente de la fin du 06" >> $LOG

# 1) attendre la fin du 06 (motif « 06_squelettes.py » : il trouve le processus Python, caffeinate et le shell)
while pgrep -f "06_squelettes.py" > /dev/null; do sleep 60; done
echo "=== fin du 06 $(date) : $(ls $R/06_squelettes/point_*.npz | wc -l | tr -d ' ') points avec squelettes" >> $LOG

# 2) barrière : contrôle du suivi des joueurs
python3 controles/controle_suivi.py --barriere >> $LOG 2>&1 \
  || { echo "=== BARRIÈRE : chaîne ARRÊTÉE $(date) (liste des points ci-dessus)" >> $LOG; exit 1; }

# 3) 07 -> 09b -> 11 -> 09b -> 11 -> stabilite_11 -> 09c
#    stabilite_11 : chiffres officiels de la classification (moyenne ± écart-type sur 10 graines, README)
#    09b deux fois : son contrôle « désaccord IA/MCP » lit les prédictions du DERNIER 11 (au 1er passage, elles
#    ne correspondent pas encore au nouveau dataset : le 09b le dit et n'applique pas le contrôle)
for s in 07_detecter_frappes.py 09b_dataset_complet.py 11_classification.py 09b_dataset_complet.py \
         11_classification.py controles/stabilite_11.py 09c_planches_impact.py; do
  echo "=== $s $(date)" >> $LOG
  python3 -u $s >> $LOG 2>&1 || { echo "=== ÉCHEC de $s $(date) : chaîne arrêtée" >> $LOG; exit 1; }
  if [ $s = 07_detecter_frappes.py ]; then                 # 3b) barrière « ordre des coups », après le 07
    python3 controles/controle_suivi.py --ordre >> $LOG 2>&1 \
      || { echo "=== BARRIÈRE ORDRE : chaîne ARRÊTÉE $(date) (liste des points ci-dessus)" >> $LOG; exit 1; }
  fi
done
echo "=== chaîne terminée $(date)" >> $LOG
