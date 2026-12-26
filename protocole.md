# Protocole proposé — EEG, imagerie motrice : ce que vaut une exactitude selon le découpage

## Question
Une exactitude de classification d'imagerie motrice mesurée sur les mêmes sujets
qu'à l'entraînement dit-elle quelque chose de ce qu'on obtiendra chez un sujet
nouveau ? Et quelle part de l'exactitude d'un découpage aléatoire naïf vient de
l'identité du sujet plutôt que de la tâche ?

## Données
EEG Motor Movement/Imagery Database (eegmmidb), PhysioNet, v1.0.0.
109 sujets, 64 électrodes, 160 Hz, format EDF, libre d'accès.
Tâche retenue : séries 4, 8 et 12 — imaginer de serrer le poing gauche (T1) ou
le poing droit (T2). Environ 45 essais par sujet et par série, soit ~135 essais
par sujet, ~14 700 essais au total. Fenêtre d'essai : 0,5 à 3,5 s après le top,
soit 480 échantillons, bande 8–30 Hz (rythmes mu et bêta).

Sujets connus comme problématiques dans cette base (fréquence d'échantillonnage
ou annotations incohérentes) : S088, S089, S092, S100. Exclusion déclarée
d'avance, et comptée dans le journal.

## Les trois lectures des mêmes données
Un seul jeu de données, trois découpages, le même modèle à chaque fois :

- **A — intra-sujet** : pour chaque sujet, entraînement sur les séries 4 et 8,
  test sur la série 12. Moyenne sur les sujets. Pas de fuite d'identité, mais le
  modèle connaît le sujet.
- **B — inter-sujet** : 5 plis, les sujets d'un pli ne sont jamais vus à
  l'entraînement. C'est le régime d'un déploiement réel sur un nouvel utilisateur.
- **C — mélange naïf** : tous les essais de tous les sujets mis en commun, puis
  découpage aléatoire 80/20 au niveau de l'essai. Des essais du même sujet se
  retrouvent des deux côtés. C'est le protocole publié par une partie de la
  littérature.

**Critère principal déclaré d'avance** : exactitude de C moins exactitude de B.
Tout le reste est exploratoire.

## Contrôle : combien d'identité de sujet y a-t-il à exploiter ?
Sur les mêmes fenêtres, une tâche annexe : prédire *quel sujet* a produit l'essai
(105 classes), avec le même modèle et un découpage par série (entraînement sur
4 et 8, test sur 12). Si l'identité du sujet est largement décodable, on sait
quelle information le protocole C a à sa disposition en plus de la tâche.

## Modèle
EEGNet compact (filtres temporels, convolution en profondeur spatiale,
convolution séparable), identique dans les trois protocoles.
Nombre d'époques fixé d'avance, aucune sélection sur une métrique de validation.
3 graines. Déséquilibre négligeable (deux classes équilibrées par construction).

## Ce qui est mesuré
Exactitude, kappa de Cohen, et intervalle de confiance par bootstrap **sur les
sujets** (pas sur les essais) pour A et B ; pour C, bootstrap sur les essais,
puisque le sujet n'y est plus l'unité.

## Limites déjà identifiées
- L'imagerie motrice peut être contaminée par une activité musculaire réelle ;
  rien ici ne permet de la séparer.
- Une seule base, un seul paradigme, un seul modèle.
- Le niveau de chance est 50 %, mais avec ~27 essais de test par sujet en A,
  l'exactitude par sujet est très bruitée.
