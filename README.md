# Ultimate tracking – le logiciel

## Installer et lancer (Windows)

1. Installer Python 3.12 depuis https://www.python.org/downloads/
   (laisser cochée la case « py launcher »).
2. Double-cliquer sur `lancer.bat`.
   - La première fois : installation des outils, 10 à 20 minutes.
   - Ensuite : le logiciel s'ouvre directement dans le navigateur (http://localhost:8765).
3. Laisser la fenêtre noire ouverte pendant l'utilisation ; la fermer pour quitter.

Les séances sont enregistrées dans `Documents\Ultimate tracking`.

## Les étapes d'une séance

1. Vidéo : la vidéo montée (caméra 1 en haut, caméra 2 en bas) et les réglages
   (joueurs par équipe, dimensions du terrain).
2. Coupure : la ligne entre les deux vues (proposée automatiquement).
3. Calage : pour chaque caméra, cliquer les repères du terrain (coins, lignes de zone,
   milieu) et quelques points le long des lignes, puis « Calculer ». Le logiciel note
   le calage (bon / moyen / mauvais), signale un repère mal cliqué, et trace le
   quadrillage pour vérifier.
4. Détection : repérer les personnes, 10 fois par seconde (carte graphique NVIDIA
   utilisée si présente). C'est l'étape longue.
5. Points : le logiciel trouve le début (alignement sur les lignes de fond) et la fin
   de chaque point ; on corrige les heures si besoin.
6. Qui est qui : calculer le suivi d'un point, puis ouvrir l'écran « Qui est qui »
   pour nommer les joueurs et corriger les erreurs ; « Recalculer le suivi » en tient compte.
7. Exports, par point : vidéo du plan (traces colorées selon la vitesse), vidéo de
   présentation (les deux caméras + le plan), données (tableau Excel : position et
   vitesse de chaque joueur, 10 fois par seconde).

Tout est rangé dans `Documents\Ultimate tracking\<séance>\point_01`, `point_02`…

## Bon à savoir

- Les sauts ne comptent pas comme des déplacements : les trajectoires sont lissées
  (un joueur qui saute reste sur place sur le plan).
- Une personne immobile pendant tout le point (public, coach) n'est pas prise pour un joueur.

## Mises à jour

Le logiciel se met à jour tout seul : sur l'accueil, un bandeau jaune
« Nouvelle version disponible » → « Mettre à jour ». Il télécharge le
programme depuis le dépôt public `dulionpaul-ai/ultimate-tracking-logiciel`
(code seulement, aucune vidéo ni donnée de match) et redémarre.
