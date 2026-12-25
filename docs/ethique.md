# Réflexion éthique

## 1. Une restauration générée n'est pas une vérité historique
Le modèle **invente** le contenu de la zone manquante à partir de ce qu'il a vu pendant l'entraînement.
Le résultat est une **hypothèse plausible**, pas une reconstitution de l'original. C'est pour cela que
le système propose **plusieurs** complétions : il n'existe pas une seule bonne réponse.

**Règles adoptées**
- chaque image générée est **étiquetée « générée »** dans la démo et dans le rapport ;
- l'outil sert à **explorer des pistes** ou à illustrer, jamais à remplacer l'expertise d'un restaurateur
  ou d'un historien de l'art ;
- on ne présente jamais une image complétée comme une photographie d'origine.

## 2. Risque de falsification
Les mêmes techniques peuvent servir à modifier une image du patrimoine pour la faire passer pour
authentique (faux documents, faux manuscrits). Le projet se limite à des **motifs décoratifs** et
signale clairement les zones générées (la démo affiche la zone considérée comme manquante).

## 3. Biais des données
Le jeu de données contient surtout certains styles et certaines couleurs de zelliges. Le modèle
reproduira ces styles et complétera mal des motifs rares (autres régions, autres époques, manuscrits).
Ces limites sont documentées dans le catalogue d'échecs (`results/figures/05_echecs_*.png`).

## 4. Respect des droits et de la culture
- uniquement des images dont la **licence** est vérifiée et notée dans `data/licences.csv` ;
- pas de photographies de personnes ;
- respect du patrimoine marocain : l'objectif est la valorisation et la pédagogie, pas l'appropriation
  ou la production commerciale de motifs.

## 5. Coût environnemental
Entraînements courts sur un seul GPU T4 (quelques heures au total), images de 128 × 128,
modèles de quelques millions de paramètres.
