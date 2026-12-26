# Protocole — EEG, imagerie motrice : ce que le découpage change au chiffre publié

Ce fichier est le protocole tel qu'il est effectivement implémenté. Il a été
réécrit après relecture : une première version annonçait 135 essais par sujet et
comparait deux découpages entraînés séparément. Les deux points étaient faux —
le détail est à la fin.

## Question
Quelle part d'une exactitude publiée en imagerie motrice tient au fait que le
sujet de test était déjà présent à l'entraînement ?

## Données
EEG Motor Movement/Imagery Database (eegmmidb), PhysioNet v1.0.0.
Séries 4, 8 et 12 : imaginer de serrer le poing gauche (T1) ou le poing droit (T2).
Le code refuse toute autre série — dans les séries 6, 10 et 14 les mêmes étiquettes
T1/T2 désignent « les deux poings » et « les deux pieds », et les confondre
reviendrait à mélanger quatre classes sous deux étiquettes.

**15 essais de tâche par série**, soit environ 45 par sujet et 4 686 après rejet, dont 4 014 analysés.
Exclusions déclarées d'avance : S089 (enregistré à 128 Hz), S088, S092 et S100
(annotations ou durées non conformes) → 105 sujets.
**15 sujets sont tirés au sort et gelés**, exclus de toute l'analyse → 90 sujets analysés.

## Prétraitement
Dans cet ordre, qui compte : filtre à phase nulle 8–30 Hz sur le signal continu ;
repérage des mauvais canaux sur les données **non référencées** (canal dont la
crête-à-crête médiane dépasse médiane + 4 × IQR des canaux de la même série) ;
interpolation depuis les voisins ; **puis** moyenne commune. L'ordre inverse
laisserait la moyenne commune répandre le bruit d'un canal fautif sur les 63 autres
avant qu'on le cherche, et laverait ce canal vers la moyenne, le rendant moins
détectable.

Fenêtre 0,5–3,5 s après le top, 480 échantillons, 64 canaux.
**Une seule fenêtre par essai, aucun chevauchement.** Une augmentation par fenêtres glissantes
appliquée *avant* le découpage mettrait des fenêtres décalées de 100 ms issues du
même essai des deux côtés ; ce protocole l'exclut par construction. Nous ne
reproduisons aucun travail publié et ne quantifions pas cet effet : c'est une
hypothèse sur l'origine des exactitudes très élevées parfois rapportées sur cette
base, pas un résultat de ce dépôt.

Normalisation par essai, sans aucune statistique inter-essais, donc sans fuite
possible. Deux versions : normalisée **par canal** pour le réseau, et à échelle
entre canaux **préservée** pour CSP, l'espace tangent et la log-variance. La
distinction n'est pas cosmétique : l'imagerie motrice se lit dans une asymétrie de
puissance entre C3 et C4, et normaliser canal par canal met leur variance à 1
toutes les deux.

Rejet d'essai aveugle aux étiquettes : crête-à-crête au-delà de médiane + 4 × IQR
des essais du sujet lui-même, ou 1 000 µV, ou canal plat. C'est un garde-fou contre
la saturation franche, pas un contrôle qualité : il écarte moins de 1 % des essais
et aucun sujet. Un seuil absolu aurait au contraire écarté 60 % des sujets, sur
leur amplitude d'enregistrement — c'est-à-dire sur la dimension même qu'examine
une étude inter-sujet.

## Critère principal : une ablation de fuite à jeu de test figé
1. Les 90 sujets sont répartis en **5 plis disjoints**. Chaque sujet sert de test
   exactement une fois.
2. Pour un pli, le jeu de test **T** est la série 12 de ses sujets.
3. Modèle **L** (avec fuite) : entraîné sur les séries 4 et 8 des sujets de test,
   plus les séries 4, 8 et 12 des autres.
4. Modèle **N** (sans fuite) : entraîné sur les autres sujets seuls. L'échange est
   déterministe — on retire de la base autant d'essais qu'on ajoute d'essais
   fuités, de sorte que L et N aient exactement la même taille.
5. **Δ_fuite = exactitude(L sur T) − exactitude(N sur T)**, apparié essai par essai.

Même jeu de test des deux côtés, même architecture, même budget, même nombre
d'essais : une seule variable est manipulée. L'inférence porte sur **l'union des
cinq plis** — 90 sujets de test — parce qu'un bootstrap sur les 18 sujets d'un seul
pli donnerait un intervalle si large que la condition d'échec serait satisfaite
mécaniquement.

Intervalle par bootstrap en grappes sur les sujets de test (2 000 tirages).
Un McNemar apparié par graine est rapporté à côté, mais sa valeur p traite les
essais comme indépendants alors qu'ils sont groupés par sujet : elle est
anticonservative et ne sert qu'à décrire.

## Décomposition descriptive (secondaire)
Sur les mêmes essais, trois lectures :
- **A mis en commun** : séries 4 et 8 de *tous* les sujets à l'entraînement, série
  12 de tous au test. Sujets connus, pas d'adjacence entre essais voisins.
- **B** : 5 plis par sujet. Sujets nouveaux — le régime d'un déploiement réel.
- **C** : mélange naïf, découpage aléatoire 80/20 au niveau de l'essai.

On rapporte C − A (fuite d'adjacence, population de test constante) et A − B (coût
du sujet nouveau). **C − B est donné sans intervalle** : l'incertitude de B porte
sur des sujets nouveaux, celle de C sur un tirage d'essais chez des sujets connus,
et les deux ne sont pas comparables.

## Modèles
Identiques dans tous les protocoles : EEGNet-8,2 (2 610 paramètres, contraintes de
norme de l'article) et deux références linéaires obligatoires — CSP(6) + LDA, et
covariances + espace tangent + régression logistique. En transfert inter-sujet les
méthodes linéaires battent régulièrement les réseaux compacts ; si Δ_fuite est du
même ordre pour les deux familles, la conclusion porte sur le protocole et non sur
le modèle.

Budget d'époques fixé a priori, sans aucune sélection sur une métrique de
validation ni sur un jeu de test. 3 graines pour le réseau ; les deux références
sont déterministes.

## Contrôles
- **Identité** : prédire quel sujet a produit l'essai (90 classes), découpage par
  série. Déclaré d'avance : seule une exactitude élevée sera interprétée ; une
  exactitude basse serait indistinguable d'un échec d'optimisation et sera
  rapportée comme non concluante. Une référence non apprise en profondeur
  (log-variance par canal + logistique) accompagne le réseau.
- **Permutation** : étiquettes permutées, sur les mêmes plis disjoints. Doit
  retomber au niveau de chance ; détecte une fuite résiduelle grossière.
- **Électrodes** : rejouer B et C sur un sous-ensemble sensori-moteur (21 canaux
  C/FC/CP) et sur un sous-ensemble volontairement non moteur (frontal + occipital).

## Condition d'échec, préenregistrée
Si Δ_fuite est inférieur à 3 points avec un intervalle contenant zéro pour les deux
familles de modèles, l'hypothèse est réfutée et c'est le résultat.

## Niveau de chance
Deux classes presque équilibrées. La proportion de la classe majoritaire du jeu de
test concerné est rapportée à côté de chaque exactitude. Aucune conclusion
individuelle par sujet : avec 15 essais de test par sujet, l'intervalle de chance à
95 % va de 25 % à 75 %, et un histogramme par sujet serait presque entièrement du
bruit d'échantillonnage.

## Limites connues avant de commencer
- Contamination musculaire irréductible : la base ne contient aucun canal EMG ou
  EOG, et rien ne permet de vérifier qu'un sujet n'a pas bougé. Ce n'est pas un
  problème pour ce qu'on mesure — une contamination constante par sujet *renforce*
  l'effet étudié, puisqu'elle est une signature de sujet.
- L'identité décodée est indissociable de la session : toutes les séries d'un sujet
  viennent d'une seule pose du bonnet.
- Moyenne commune et interpolation rendent les covariances déficientes en rang.
  CSP utilise une régularisation Ledoit-Wolf et l'espace tangent une régularisation
  diagonale, mais c'est un piège connu de la littérature riemannienne.
- Le seuil de rejet d'un sujet est calculé sur ses trois séries, série 12 comprise.
  C'est aveugle aux étiquettes et appliqué à l'identique à L et à N, donc sans effet
  sur Δ, mais c'est une transduction : dans un déploiement réel sur un sujet
  nouveau, ce seuil ne serait pas disponible.
- Une seule base, un seul paradigme.

## Ce qui a changé après relecture
La première version de ce protocole annonçait « environ 45 essais par sujet et par
série, soit ~135 par sujet, ~14 700 au total ». Le vrai compte est 15 par série,
45 par sujet, 4 686 après rejet, dont 4 014 analysés — un facteur trois. Le protocole A y était décrit comme
intra-sujet, ce qui aurait entraîné le réseau sur une trentaine d'essais et produit
un résultat ininterprétable pour des raisons d'optimisation.

Le critère principal était C − B. Il additionne trois choses : la fuite d'identité,
la fuite d'adjacence entre essais voisins d'une même série, et une population de
test différente. Un écart de trente points n'aurait rien permis d'attribuer. Il est
remplacé par l'ablation ci-dessus, et C − B n'est plus que descriptif.

Le kappa de Cohen, annoncé puis retiré : avec deux classes équilibrées il vaut
2 × exactitude − 1 et n'apporte aucune information indépendante.
