# L'identité du sujet est décodable à 89 %. Elle ne vaut presque rien.

En imagerie motrice EEG, on répète qu'un découpage train/test tiré au hasard sur
les essais gonfle les résultats, parce que le modèle reconnaît le sujet plutôt que
la tâche. Ce dépôt mesure ce que ce raccourci rapporte réellement, sur les mêmes
essais et avec le même modèle.

Réponse : **entre −0,3 et +3,5 points d'exactitude selon le modèle** — alors que
l'identité du sujet est décodable à 88,6 % sur exactement ces fenêtres, parmi
90 sujets.

![résultats](results/figure.png)

## Données
EEG Motor Movement/Imagery Database (eegmmidb), PhysioNet v1.0.0, séries 4, 8 et 12 :
imaginer de serrer le poing gauche (T1) ou le poing droit (T2).

**15 essais par série, environ 45 par sujet, 4 686 au total** (2 368 gauche,
2 318 droite). C'est trois fois moins que ce qu'annonçait notre premier protocole,
et c'est ce qui dimensionne tout le reste.

105 sujets après les exclusions déclarées d'avance (S089 est à 128 Hz ; S088, S092
et S100 ont des annotations non conformes). **15 sujets sont gelés** et exclus de
toute l'analyse → 90 sujets analysés.

Prétraitement, dans cet ordre : filtre à phase nulle 8–30 Hz ; repérage des mauvais
canaux sur les données **non référencées** ; interpolation ; **puis** moyenne
commune. L'ordre inverse laisserait la moyenne commune répandre le bruit d'un canal
fautif sur les 63 autres avant qu'on le cherche. 259 canaux interpolés sur
315 séries, médiane 0 par série.

Rejet d'essai relatif au sujet, aveugle aux étiquettes : **37 essais sur 4 723
(0,8 %), aucun sujet écarté**. Ce n'est pas un contrôle qualité, c'est un garde-fou
contre la saturation, et il faut le dire ainsi. Un seuil absolu en microvolts aurait
au contraire écarté 60 % des sujets — la crête-à-crête médiane d'un essai va de
27 µV à 253 µV selon le sujet — et les aurait écartés sur leur amplitude
d'enregistrement, c'est-à-dire sur la dimension même qu'examine une étude
inter-sujet.

**Une seule fenêtre par essai, aucun chevauchement.** C'est le point le plus
important pour lire les chiffres ci-dessous.

## Le critère principal : une ablation, pas une comparaison de protocoles

Comparer « découpage naïf » et « découpage par sujet » additionne trois choses : la
fuite d'identité, la fuite d'adjacence entre essais voisins, et une population de
test différente. Un écart ne permet alors d'attribuer rien du tout.

Ici, les 90 sujets sont répartis en **5 plis disjoints**. Pour chaque pli, le jeu de
test est la série 12 de ses sujets (269 essais), et deux modèles sont entraînés :

- **L** voit les séries 4 et 8 des sujets de test, plus les autres sujets ;
- **N** ne voit que les autres sujets.

L'échange est déterministe : 538 essais fuités entrent, 538 essais génériques
sortent, donc **3 207 essais d'entraînement des deux côtés**. Même jeu de test, même
architecture, même budget, même taille : une seule variable manipulée.
L'inférence porte sur l'union des cinq plis — 1 337 essais, 90 sujets.

| Modèle | avec fuite | sans fuite | **Δ** | IC 95 % (bootstrap sur les sujets) | écart-type entre plis |
|---|---|---|---|---|---|
| EEGNet | 0,664 | 0,650 | **+1,5 pt** | [−0,4 ; +3,3] | 1,7 pt |
| CSP + LDA | 0,623 | 0,626 | **−0,3 pt** | [−1,6 ; +1,1] | 1,3 pt |
| Espace tangent | 0,612 | 0,577 | **+3,5 pt** | [+1,1 ; +6,0] | 2,7 pt |

Classe majoritaire du jeu de test : 0,503.

## Les trois lectures des mêmes essais

| Modèle | mélange naïf (C) | sujets connus (A) | sujets nouveaux (B) | C − B |
|---|---|---|---|---|
| EEGNet | 0,662 | 0,666 | 0,643 | **+1,9 pt** |
| CSP + LDA | 0,623 | 0,623 | 0,618 | **+0,4 pt** |
| Espace tangent | 0,582 | 0,633 | 0,579 | **+0,2 pt** |

## Ce que ça dit

**Le raccourci coûte beaucoup moins que sa réputation.** Un découpage aléatoire au
niveau de l'essai ne gagne que 1,9 point sur un découpage par sujet pour EEGNet, et
moins d'un demi-point pour les deux références linéaires. L'ablation donne le même
ordre de grandeur. Ce n'est pas rien, mais ce n'est pas non plus ce qui sépare 65 %
de 95 %.

**L'information est pourtant massivement disponible.** Sur ces mêmes fenêtres, une
régression logistique sur la simple log-variance par canal identifie le sujet parmi
90 avec **88,6 % d'exactitude** (niveau de chance 1,1 %) ; EEGNet fait 83,7 %. Le
modèle a donc sous la main de quoi reconnaître le sujet presque à coup sûr, et il
n'en tire que quelques points sur la tâche. Savoir *qui* produit un essai n'aide
presque pas à savoir *quelle main* il imagine.

**Alors d'où viennent les 95 à 99 % publiés sur cette base ?** Pas d'ici. Nous
n'utilisons **qu'une fenêtre par essai**. Les exactitudes très élevées de la
littérature sur eegmmidb viennent très majoritairement d'une augmentation par
fenêtres glissantes appliquée *avant* le découpage : des fenêtres décalées de
100 ms issues du même essai se retrouvent alors des deux côtés. C'est une fuite d'un
autre ordre que celle qu'on mesure ici, et c'est elle qu'il faudrait déclarer.

**Le modèle compte plus que le protocole.** L'espace tangent est le seul dont
l'intervalle exclut zéro (+3,5 points, IC [+1,1 ; +6,0], McNemar p = 0,016), et
c'est aussi celui qui perd le plus en passant à des sujets nouveaux (−5,4 points de
A à B). Les méthodes à covariances sont très spécifiques au sujet : elles profitent
le plus d'une fuite d'identité et souffrent le plus de son absence. CSP + LDA ne
gagne rien du tout. Conclusion : « quelle part de ce chiffre vient du découpage ? »
n'a pas de réponse unique, elle dépend de la famille de modèles.

**La condition d'échec préenregistrée est partiellement satisfaite**, et nous la
rapportons telle quelle. Elle disait : si Δ < 3 points avec un intervalle contenant
zéro pour les deux familles, l'hypothèse est réfutée. C'est le cas pour EEGNet
(+1,5) et pour CSP + LDA (−0,3) ; ce n'est pas le cas pour l'espace tangent. Nous ne
revendiquons donc pas d'effet général, seulement un effet dépendant du modèle.

## Contrôles

- **Permutation.** Étiquettes permutées, mêmes plis disjoints : 0,499 en moyenne
  (plis : 0,497 / 0,478 / 0,519 / 0,485 / 0,517). Aucune fuite résiduelle grossière
  dans la chaîne.
- **Spécificité spatiale.** Les mêmes protocoles sur 21 canaux sensori-moteurs
  (C, FC, CP) et sur 21 canaux volontairement non moteurs (frontal, occipital) :

| Sous-ensemble | EEGNet, sujets nouveaux | Espace tangent, sujets nouveaux |
|---|---|---|
| 64 canaux | 0,643 | 0,579 |
| 21 canaux sensori-moteurs | 0,629 | 0,607 |
| 21 canaux non moteurs | 0,554 | 0,544 |

  Les canaux non moteurs restent au-dessus du hasard (0,55), donc une partie du
  signal ne vient pas du cortex moteur — mais l'essentiel en vient. À noter : avec
  21 canaux moteurs, l'espace tangent fait **mieux** qu'avec 64, ce qui est cohérent
  avec la déficience de rang des covariances sur le montage complet.

## Limites

- **Puissance.** 1 337 essais de test et 90 grappes. Les intervalles font ±2 à
  ±2,5 points : cette expérience peut distinguer « environ zéro » de « environ cinq
  points », pas « un point » de « deux points ».
- **McNemar anticonservatif.** Les valeurs p rapportées à côté des intervalles
  traitent les essais comme indépendants alors qu'ils sont groupés par sujet
  (15 essais chacun). L'inférence déclarée repose sur le bootstrap en grappes, pas
  sur elles.
- **Comparaisons multiples.** Trois modèles, trois protocoles, deux sous-ensembles
  d'électrodes, sans aucune correction. Seule l'ablation est préenregistrée.
- **L'identité décodée est celle d'une session.** Toutes les séries d'un sujet
  viennent d'une seule pose du bonnet : ce qui est reconnu est indissociable du
  placement des électrodes et des impédances. Ce n'est pas une faiblesse du contrôle
  — c'est exactement ce dont un découpage naïf dispose — mais ce n'est pas de
  l'identité physiologique.
- **Contamination musculaire irréductible.** La base ne contient aucun canal EMG ou
  EOG, et rien ne permet de vérifier qu'un sujet n'a pas bougé. Une contamination
  constante par sujet *renforcerait* l'effet mesuré, puisqu'elle est une signature
  de sujet ; le fait qu'on en mesure si peu est donc d'autant plus notable.
- **Covariances déficientes en rang.** Moyenne commune et interpolation réduisent le
  rang ; CSP utilise une régularisation Ledoit-Wolf et l'espace tangent une
  régularisation diagonale, mais c'est un piège connu de l'approche riemannienne.
- **Le seuil de rejet d'un sujet est calculé sur ses trois séries**, série 12
  comprise. Aveugle aux étiquettes et appliqué à l'identique à L et à N, donc sans
  effet sur Δ, mais c'est une transduction : sur un sujet réellement nouveau, ce
  seuil ne serait pas disponible.
- **Budget d'époques fixé a priori** (60), sans sélection sur une métrique de
  validation ni sur un jeu de test. Les 15 sujets gelés n'ont servi à aucun réglage :
  ils sont simplement exclus.
- **EEGNet s'écarte de l'article** sur la longueur des noyaux temporels (64 et 16
  échantillons au lieu de la moitié de la fréquence d'échantillonnage). Les
  contraintes de norme de l'article sont, elles, implémentées.
- Une seule base, un seul paradigme, une seule fenêtre temporelle.

## Reproduire

```bash
pip install -r requirements.txt
python src/preparer.py --data brut --out essais      # téléchargement PhysioNet + essais
cd src && python experiences.py --essais ../essais --out ../results \
    --epoques 60 --graines 3 --partitions 5
python src/figure.py --results results
```

104 minutes sur un GPU T4, dont environ 97 entraînements d'EEGNet (2 610 paramètres).
`experiences.py` se lance depuis `src/`.

## Données et licence

Goldberger, A. *et al.* (2000), « PhysioBank, PhysioToolkit, and PhysioNet »,
*Circulation* 101(23) ; Schalk, G. *et al.* (2004), « BCI2000: A General-Purpose
Brain-Computer Interface System », *IEEE TBME* 51(6).
Jeu : EEG Motor Movement/Imagery Database v1.0.0, PhysioNet.

Code sous licence MIT (voir `LICENSE`) ; les données gardent la leur. Aucun
enregistrement n'est redistribué ici.

## Contenu

```
protocole.md          le protocole, et ce qui y a changé après relecture
src/preparer.py       téléchargement, prétraitement, rejet, cache des essais
src/modeles.py        EEGNet, CSP + LDA, espace tangent
src/experiences.py    ablation, décomposition, contrôles
src/figure.py
results/resultats.json
results/figure.png
```
