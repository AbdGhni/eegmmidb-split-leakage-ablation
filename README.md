# L'identité du sujet est décodable à 88,6 %. Mettre le sujet de test dans l'entraînement ne rapporte que −0,3 à +3,5 points.

En imagerie motrice EEG, on répète qu'un découpage train/test tiré au hasard sur les
essais gonfle les résultats, parce que le modèle reconnaît le sujet plutôt que la
tâche. Ce dépôt mesure ce que ce raccourci rapporte, par une ablation : même jeu de
test figé, même architecture, même nombre d'essais d'entraînement, une seule variable
changée.

![résultats](results/figure.png)

## Données

EEG Motor Movement/Imagery Database (eegmmidb), PhysioNet v1.0.0, séries 4, 8 et 12 :
imaginer de serrer le poing gauche (T1) ou le poing droit (T2).

**15 essais par série, environ 45 par sujet.** 4 723 essais lus sur les 105 sujets
retenus, 4 686 après rejet ; **l'analyse porte sur les 90 sujets non gelés, soit
4 014 essais** (clé `essais` de `results/resultats.json`). C'est trois fois moins que
ce qu'annonçait notre premier protocole, et c'est ce qui dimensionne tout le reste.

105 sujets après les exclusions déclarées d'avance (S089 est à 128 Hz ; S088, S092 et
S100 ont des annotations non conformes). **15 sujets sont tirés au sort et gelés**,
exclus de toute l'analyse → 90 sujets analysés.

Prétraitement, dans cet ordre : filtre à phase nulle 8–30 Hz ; repérage des mauvais
canaux sur les données **non référencées** ; interpolation ; **puis** moyenne commune.
L'ordre inverse laisserait la moyenne commune répandre le bruit d'un canal fautif sur
les 63 autres avant qu'on le cherche. 259 canaux interpolés sur 315 séries, médiane 0
par série (`essais/stats_eeg.json`).

Rejet d'essai relatif au sujet, aveugle aux étiquettes : **37 essais sur 4 723
(0,8 %)**, et aucun sujet écarté (critère déclaré d'avance : sujet écarté au-delà de
20 % d'essais rejetés ; aucun ne l'a été). Ce n'est pas un contrôle qualité, c'est un
garde-fou contre la saturation, et il faut le dire ainsi. Dans nos relevés, la
crête-à-crête médiane d'un essai va de 27 µV à 253 µV selon le sujet : un seuil absolu
en microvolts aurait écarté environ 60 % des sujets, et les aurait écartés sur leur
amplitude d'enregistrement — c'est-à-dire sur la dimension même qu'examine une étude
inter-sujet.

**Une seule fenêtre par essai, aucun chevauchement.** C'est le point le plus important
pour lire les chiffres ci-dessous.

## Le critère principal : une ablation, pas une comparaison de protocoles

Comparer « découpage naïf » et « découpage par sujet » additionne trois choses : la
fuite d'identité, la fuite d'adjacence entre essais voisins, et une population de test
différente. Un écart ne permet alors d'attribuer rien du tout.

Ici, les 90 sujets sont répartis en **5 plis disjoints** de 18 sujets. Pour chaque pli,
le jeu de test est la série 12 de ses sujets (**264 à 269 essais selon le pli, 1 337 au
total**), et deux modèles sont entraînés :

- **L** voit les séries 4 et 8 des sujets de test, plus les autres sujets ;
- **N** ne voit que les autres sujets.

L'échange est déterministe et interne à chaque pli : **531 à 538 essais fuités entrent,
autant d'essais génériques sortent**, de sorte que L et N ont exactement la même taille
(**3 207 à 3 215 essais d'entraînement selon le pli**). Même jeu de test, même
architecture, même budget, même taille : une seule variable manipulée. L'inférence
porte sur l'union des cinq plis — 1 337 essais, 90 sujets.

| Modèle | avec fuite | sans fuite | **Δ** | IC 95 % (bootstrap en grappes sur les sujets, 2 000 tirages) | écart-type entre plis |
|---|---|---|---|---|---|
| EEGNet | 0,664 | 0,650 | **+1,5 pt** | [−0,4 ; +3,3] | 1,7 pt |
| CSP + LDA | 0,623 | 0,626 | **−0,3 pt** | [−1,6 ; +1,1] | 1,3 pt |
| Espace tangent | 0,612 | 0,577 | **+3,5 pt** | [+1,1 ; +6,0] | 2,7 pt |

Classe majoritaire du jeu de test : 0,503.

Une réserve sur le mot « une seule variable » : à taille d'entraînement constante, L
reçoit 538 essais issus de 18 sujets là où N en reçoit autant issus de 72. La diversité
inter-sujet de l'entraînement varie donc en même temps que la présence des sujets de
test, en sens inverse de l'effet attendu. Δ est à ce titre plutôt un minorant de la
fuite d'identité qu'une mesure non confondue.

## Les trois lectures des mêmes essais

| Modèle | mélange naïf (C) | sujets connus (A) | sujets nouveaux (B) | C − B |
|---|---|---|---|---|
| EEGNet | 0,662 | 0,666 | 0,643 | **+1,9 pt** |
| CSP + LDA | 0,623 | 0,623 | 0,618 | **+0,4 pt** |
| Espace tangent | 0,582 | 0,633 | 0,579 | **+0,2 pt** |

## Ce que ça dit

**Le raccourci coûte beaucoup moins que sa réputation — pour EEGNet, et sous réserve.**
Un découpage aléatoire au niveau de l'essai gagne 1,9 point sur un découpage par sujet
pour EEGNet, et moins d'un demi-point pour les deux références linéaires. L'ablation,
seul critère préenregistré, donne le même ordre de grandeur pour EEGNet. Ce n'est pas
rien, mais ce n'est pas non plus ce qui sépare 65 % de 95 %.

Trois réserves, sans lesquelles ces chiffres seraient surinterprétés. **(a)** A, B et C
ne sont pas évalués sur les mêmes essais : C sur 803 essais tirés dans les trois séries
de sujets connus, B sur les 4 014 essais en sujets nouveaux, A sur les 1 337 essais de
la série 12. A − B confond donc le coût du sujet nouveau avec le changement de série
testée. **(b)** Chacune de ces trois lectures repose sur **une seule réalisation** du
tirage : les écarts-types publiés ne portent que sur les graines du réseau et sont nuls
pour les deux modèles déterministes. Ces différences n'ont **aucun intervalle**, et nous
ne les traitons pas comme des estimations. **(c)** Pour l'espace tangent, C − B vaut
+0,2 point alors que l'ablation donne +3,5 et que C − A vaut −5,1 : chez ce modèle, les
trois composantes de C − B se compensent. **Un C − B petit n'est donc pas une preuve
qu'il n'y a pas de fuite d'identité** — c'est précisément pourquoi le critère principal
n'est pas C − B.

**L'information est pourtant massivement disponible.** Sur ces mêmes fenêtres (série 12,
1 337 essais, 90 classes), une régression logistique sur la simple log-variance par
canal identifie le sujet avec **88,6 %** d'exactitude — niveau de chance 1,1 %, classe
majoritaire 1,1 % également. EEGNet fait 83,7 %, mais sur une entrée différente : le
réseau reçoit les données normalisées par canal, où la log-variance est identiquement
nulle, tandis que la référence reçoit la version à échelle inter-canaux préservée. Les
deux chiffres ne sont donc pas directement comparables.

Mais la disponibilité d'une signature ne dit rien de sa convertibilité, et il faut se
garder d'une conclusion causale : **ce que mesure l'ablation n'est pas la valeur de
l'identité en tant que telle**, c'est ce que rapporte la présence des séries 4 et 8 des
sujets de test à l'entraînement — un paquet qui contient aussi le placement du bonnet,
les impédances et le rapport signal/bruit propre au sujet. Nous ne manipulons jamais
l'identité comme variable, et nous ne pouvons donc pas lui attribuer l'effet mesuré.

**Alors d'où viennent les 95 à 99 % parfois publiés sur cette base ?** Pas d'ici — mais
nous ne pouvons pas répondre à leur place : **nous n'avons reproduit aucun de ces
travaux, et ce dépôt n'en propose pas de recension**. Ce que nous pouvons dire est
négatif et limité : nous n'utilisons qu'une fenêtre par essai, et nous n'atteignons pas
ces chiffres. **Hypothèse, non testée ici** : une part de l'écart tiendrait à une
augmentation par fenêtres glissantes appliquée *avant* le découpage, des fenêtres
décalées de 100 ms issues du même essai se retrouvant alors des deux côtés — une fuite
d'un autre ordre que celle qu'on mesure, et que notre protocole exclut par construction.
La vérifier demanderait de réimplémenter ces pipelines avec et sans chevauchement, à jeu
de test figé ; nous ne l'avons pas fait. Ce que nous soutenons, c'est seulement que la
fuite d'identité telle que nous la mesurons ne suffit pas à expliquer un tel écart.

**Le modèle compte plus que le protocole — et le seul effet significatif est celui du
modèle le plus faible.** L'espace tangent est le seul dont l'intervalle exclut zéro
(+3,5 points, IC [+1,1 ; +6,0], McNemar p = 0,016), et c'est aussi celui qui perd le
plus en passant à des sujets nouveaux (−5,4 points de A à B). Deux réserves avant d'y
lire une propriété des méthodes à covariances. **Primo, c'est le modèle le moins
performant en valeur absolue** : 0,577 sans fuite, contre 0,650 pour EEGNet et 0,503
pour la classe majoritaire. Un modèle qui exploite mal la tâche a plus de marge à
regagner par une calibration sujet-spécifique ; « les covariances sont spécifiques au
sujet » et « le modèle le plus faible profite le plus d'un indice auxiliaire » prédisent
ici la même chose, et notre dispositif ne les sépare pas. Aucun des trois modèles n'a
reçu de réglage, donc leurs niveaux absolus ne sont pas comparables à soin égal.
**Secundo, l'effet est hétérogène entre plis** : +7,8 / +3,7 / +4,1 / −0,4 / +2,3
points. Le premier pli pèse lourd — le modèle sans fuite y tombe à 0,550, presque au
niveau de la classe majoritaire — et sans lui la moyenne serait de +2,4 points.
CSP + LDA, l'autre référence linéaire, ne gagne rien du tout. Avec 90 sujets, nous
n'avons pas la puissance de trancher par famille de modèles.

**La condition d'échec préenregistrée n'est pas satisfaite, et elle était mal
formulée.** Elle disait : si Δ < 3 points avec un intervalle contenant zéro **pour les
deux familles de modèles**, l'hypothèse est réfutée. Pour la famille réseau (EEGNet,
+1,5, IC [−0,4 ; +3,3]) les deux clauses sont vérifiées. Pour la famille linéaire, les
deux modèles divergent : CSP + LDA les vérifie (−0,3, IC [−1,6 ; +1,1]), l'espace
tangent non (+3,5, IC [+1,1 ; +6,0], qui exclut zéro). La condition exigeant les deux
familles, elle est **non satisfaite** — l'hypothèse n'est pas réfutée au sens
préenregistré. Deux défauts du préenregistrement sont à inscrire au passif : il ne
précisait pas comment agréger deux modèles d'une même famille lorsqu'ils divergent, et
son seuil de 3 points est de toute façon **indécidable** pour l'espace tangent, dont
l'intervalle contient 3. Nous ne revendiquons donc aucun effet général, seulement un
effet dépendant du modèle — et nous n'invoquons pas une réfutation que la règle, telle
qu'elle était écrite, ne nous accorde pas.

## Contrôles

- **Permutation.** Étiquettes permutées, une partition par sujet en 5 plis disjoints
  (tirée indépendamment de celle de l'ablation) : 0,499 en moyenne (plis : 0,497 /
  0,478 / 0,519 / 0,485 / 0,517). Aucune fuite résiduelle grossière dans la chaîne.
- **Spécificité spatiale.** Les mêmes protocoles sur 21 canaux sensori-moteurs
  (C, FC, CP) et sur 21 canaux volontairement non moteurs (frontal, occipital) :

| Sous-ensemble | EEGNet, sujets nouveaux | Espace tangent, sujets nouveaux |
|---|---|---|
| 64 canaux | 0,643 | 0,579 |
| 21 canaux sensori-moteurs | 0,629 | 0,607 |
| 21 canaux non moteurs | 0,554 | 0,544 |

  Les canaux non moteurs restent au-dessus du hasard. **Nous ne concluons pas de là
  qu'une partie du signal est d'origine extra-motrice** : la référence en moyenne
  commune soustrait à chaque canal la moyenne des 64, donc un canal occipital contient
  déjà une fraction de C3 et de C4. Un sous-ensemble « non moteur » n'est pas exempt de
  signal moteur par construction, et la conduction volumique comme l'activité oculaire
  sur les dérivations frontales vont dans le même sens. Ce contrôle montre seulement que
  le signal n'est **pas exclusivement** porté par les dérivations sensori-motrices, ce
  qui est attendu avec ce montage ; il ne localise rien. L'espace tangent fait par
  ailleurs légèrement mieux avec 21 canaux moteurs qu'avec 64 (0,607 contre 0,579) :
  l'écart est du même ordre que son incertitude, il repose sur une réalisation unique de
  la partition et n'a pas d'intervalle. Il est compatible avec la déficience de rang des
  covariances sur le montage complet comme avec un simple effet de dimension
  (2 080 descripteurs tangents contre 231), et nous ne tranchons pas.

## Limites

- **Fuite d'évaluation, pas calibration.** Ce que mesure l'ablation — l'apport des
  propres données du sujet de test — n'est pas une faute dans un BCI réel, où la
  calibration par sujet est le mode de fonctionnement nominal. C'en est une quand on
  annonce un chiffre présenté comme inter-sujet. C'est cette seconde situation que ce
  dépôt mesure.
- **Le jeu de test est toujours la série 12**, la dernière de la session. Fatigue,
  dérive d'impédance, somnolence : tout ce qui distingue la série 12 des séries 4 et 8
  est confondu avec « sujet nouveau » dans A − B. C'est la limite la plus facile à
  soulever et elle est réelle.
- **Puissance.** 1 337 essais de test et 90 grappes. Les demi-intervalles font ±1,4 à
  ±2,5 points : cette expérience distingue « environ zéro » de « environ cinq points »,
  pas « un point » de « deux points ».
- **McNemar anticonservatif.** Les valeurs p rapportées traitent les essais comme
  indépendants alors qu'ils sont groupés par sujet (15 essais chacun). L'inférence
  déclarée repose sur le bootstrap en grappes, pas sur elles.
- **Variabilité du découpage non estimée.** A, B et C reposent chacun sur une seule
  réalisation. Répéter la partition dix fois aurait été la bonne chose à faire ; nous ne
  l'avons pas fait.
- **Aucune analyse de sensibilité.** Bande 8–30 Hz, fenêtre 0,5–3,5 s, 480 échantillons,
  seuil de rejet à 4 × IQR, 6 composantes CSP, régularisation 1e-3 : tous fixés, aucun
  balayage.
- **Comparaisons multiples.** Trois modèles, trois protocoles, deux sous-ensembles
  d'électrodes, sans correction. Seule l'ablation est préenregistrée ; la comparaison
  entre modèles ne l'est pas.
- **L'identité décodée est celle d'une session.** Toutes les séries d'un sujet viennent
  d'une seule pose du bonnet : ce qui est reconnu est indissociable du placement des
  électrodes et des impédances. Ce n'est pas une faiblesse du contrôle — c'est
  exactement ce dont un découpage naïf dispose — mais ce n'est pas de l'identité
  physiologique.
- **Contamination musculaire irréductible.** La base ne contient aucun canal EMG ou EOG.
  Une contamination constante par sujet *renforcerait* l'effet mesuré, puisqu'elle est
  une signature de sujet ; le fait qu'on en mesure si peu est d'autant plus notable.
- **Covariances déficientes en rang.** Moyenne commune et interpolation réduisent le
  rang ; CSP utilise une régularisation Ledoit-Wolf et l'espace tangent une
  régularisation diagonale, mais c'est un piège connu de l'approche riemannienne.
- **Le seuil de rejet d'un sujet est calculé sur ses trois séries**, série 12 comprise.
  Aveugle aux étiquettes et appliqué à l'identique à L et à N, donc sans effet sur Δ,
  mais c'est une transduction : sur un sujet réellement nouveau, ce seuil ne serait pas
  disponible.
- **Budget d'époques fixé a priori** (60), sans sélection sur une métrique de validation
  ni sur un jeu de test. Les 15 sujets gelés n'ont servi à aucun réglage : ils sont
  simplement exclus.
- **EEGNet s'écarte de l'article** sur la longueur des noyaux temporels (64 et 16
  échantillons au lieu de la moitié de la fréquence d'échantillonnage). Les contraintes
  de norme de l'article sont, elles, implémentées.
- Une seule base, un seul paradigme, une seule fenêtre, une seule bande.

## Ce qu'on peut en faire

Trois recommandations, qui ne coûtent rien à qui publie sur ce genre de base :
déclarer le découpage ; déclarer si les fenêtres se chevauchent et si l'augmentation
précède le découpage ; et rapporter le chiffre en sujets nouveaux à côté du chiffre
principal, même quand il est moins flatteur.

## Reproduire

```bash
pip install -r requirements.txt
python src/preparer.py --data brut --out essais      # téléchargement PhysioNet + essais
cd src && python experiences.py --essais ../essais --out ../results \
    --epoques 60 --graines 3 --partitions 5
python src/figure.py --results results
```

104 minutes sur un GPU T4, dont 101 entraînements d'EEGNet (2 610 paramètres).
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
protocole.md             le protocole, et ce qui y a changé après relecture
src/preparer.py          téléchargement, prétraitement, rejet, cache des essais
src/modeles.py           EEGNet, CSP + LDA, espace tangent
src/experiences.py       ablation, décomposition, contrôles
src/figure.py
essais/stats_eeg.json    statistiques du prétraitement, par sujet
results/resultats.json   toutes les sorties chiffrées
results/figure.png
```
