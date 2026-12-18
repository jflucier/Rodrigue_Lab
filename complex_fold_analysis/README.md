# complex_fold_analysis

Chaîne d'outils pour identifier les partenaires protéiques d'un appât par criblage
structural : criblage ESMFold à l'échelle du protéome, puis confirmation AlphaFold 3 /
AlphaFast des candidats, puis analyse par paire de chaînes des complexes obtenus.

Ce document décrit la procédure, les statistiques produites, les corrections apportées à
l'analyse initiale et les validations qui les justifient. Il est générique : il ne suppose
rien de l'appât ni du protéome criblé.

Dernière mise à jour : 2026-12-17.

---

## 1. Procédure

```
protéome complet (ici ~105 000 séquences, réparties en bins de longueur)
        │
        ▼
  [1] ESMFold — fold à 2 chaînes : appât + chaque protéine candidate
        │
        ▼
  [2] esmfold_find_complexes.py — contacts CA–CA, densité d'interface, pLDDT d'interface
        │     filtre : densité ≥ seuil
        ▼
  [3] AlphaFast / AF3 — fold multimère de confirmation des candidats retenus
        │     submit_afast_align.slurm  →  submit_afast_fold.slurm
        ▼
  [4] afast_find_complexes.py — ipSAE, ipTM par paire, PAE, contacts, assemblage en complexes
```

L'étage 1 est un filtre à haut débit et faible spécificité ; l'étage 3 est la mesure. Le
rapport de coût entre les deux est de l'ordre de 50 : c'est ce qui justifie le filtre, pas sa
qualité prédictive (§5.1).

### Scripts

| Fichier | Rôle |
|---|---|
| `esmfold_find_complexes.py` | Analyse des contacts des folds ESMFold (étage 2) |
| `esmfold_find_complexes.slurm` | Soumission SLURM du précédent, un job par bin |
| `afast_generate_input_json.protein.py` | Génère les JSON d'entrée AF3 depuis la feuille de folds |
| `afast_generate_input_json.rna.py` | Idem pour les complexes protéine–ARN |
| `afast_generate_submittion.py` | Génère les scripts de soumission |
| `example_submit_afast_align.slurm` | Étape MSA / alignement |
| `example_submit_afast_fold.slurm` | Étape de repliement |
| `afast_find_complexes.py` | **Analyse par paire de chaînes des folds AF3 (étage 4)** |
| `afast_find_complexes.slurm` | Soumission SLURM du précédent |
| `find_bait_contacts.py` | Script d'origine, un compte de contacts par fold. Conservé pour référence ; remplacé par `afast_find_complexes.py` |

### Feuille de folds

Les étages 3 et 4 reposent sur une feuille TSV décrivant chaque fold :

```
multimer_name  protein1_name  protein1_nbr  protein1_PDB  protein1_seq  protein2_name  ...
```

`nbr` est le nombre de copies de la chaîne. Les colonnes se répètent par quadruplet pour
`protein3`, `protein4`, etc.

> **L'en-tête doit couvrir toutes les colonnes.** Une feuille dont l'en-tête s'arrête à
> `protein2_seq` alors que certaines lignes portent une troisième protéine verra ces colonnes
> silencieusement ignorées par `csv.DictReader`, et la chaîne correspondante disparaîtra de
> l'analyse. `afast_find_complexes.py` récupère désormais les colonnes de fin sans en-tête en
> `protein{k}_name/nbr/PDB/seq`, mais mieux vaut une feuille correcte.

Les chaînes AF3 sont attribuées dans cet ordre : A, B, C… pour `protein1` × `nbr`, puis
`protein2` × `nbr`, et ainsi de suite. Le générateur de JSON ajoute au nom de dossier un
suffixe `__<dernière protéine>`.

> **`multimer_name` doit être unique.** Deux lignes portant le même nom produisent le même
> nom de fichier JSON : l'un des folds écrase l'autre avant repliement, sans erreur et sans
> trace. `afast_find_complexes.py` émet un `WARNING: multimer_name '...' appears more than
> once` au démarrage — à vérifier systématiquement, en particulier quand plusieurs feuilles
> sont fusionnées.

---

## 2. Statistiques de fold

Section de référence. Les sections suivantes y renvoient.

### 2.1 Sorties brutes des modèles

Celles-ci viennent du prédicteur, pas de nos scripts.

**pLDDT** — *predicted Local Distance Difference Test*. Confiance **par résidu** sur la
position locale, de 0 à 100. Écrit dans la colonne B-factor du PDB ou du CIF.
Lecture usuelle : > 90 très fiable, 70–90 fiable, 50–70 incertain, < 50 probablement
désordonné. C'est une mesure **intra-chaîne** : un pLDDT élevé ne dit rien sur le placement
relatif de deux chaînes. Un appât intrinsèquement désordonné aura un pLDDT moyen bas (dans ce
jeu : 36,4) avec éventuellement un ou deux blocs structurés qui ressortent.

> Piège d'échelle : certaines implémentations écrivent le pLDDT sur 0–1 au lieu de 0–100.
> `esmfold_find_complexes.py` détecte le cas et multiplie par 100.

**PAE** — *Predicted Aligned Error*. Matrice résidu × résidu, en ångströms. La cellule (i, j)
est l'erreur attendue sur la position du résidu j quand le modèle est aligné sur le résidu i.
Contrairement au pLDDT, elle est **inter-chaîne** : c'est elle qui porte l'information sur la
position relative de deux chaînes. Basse dans un bloc inter-chaîne (< 10 Å) = le modèle sait
où l'une est par rapport à l'autre. La matrice n'est pas symétrique, d'où l'intérêt de lire
les deux directions.

Elle vit dans `*_confidences.json` et pèse lourd : 12 à 23 Mo par fold pour des protéines de
1 000 à 1 600 résidus. C'est le facteur limitant en mémoire et en entrées-sorties de l'étage 4.

**pTM** et **ipTM** — *predicted TM-score*, de 0 à 1, tous deux dérivés de la PAE. Le **pTM**
est le score global : il porte sur toutes les paires de résidus, intra- et inter-chaînes.
L'**ipTM** est restreint aux paires **inter-chaînes** — il est donc déjà spécifique de
l'interface, contrairement au pTM. Convention courante : ipTM > 0,8 confiant, 0,6–0,8
plausible, < 0,5 probablement faux.

L'ipTM reste néanmoins **dilué par la taille**, pour deux raisons distinctes de sa portée :
la moyenne court sur *toutes* les paires inter-chaînes, dont l'immense majorité est loin de
l'interface et contribue à peu près zéro ; et le d0 de la formule TM est fixé par la longueur
totale du complexe. Une petite interface réelle dans un gros complexe donne donc un ipTM bas.
C'est exactement ce que l'ipSAE corrige (§2.3), en restreignant la moyenne aux résidus dont la
PAE passe sous un seuil et en recalculant le d0 sur ce sous-ensemble.

**`chain_pair_iptm`** et **`chain_pair_pae_min`** — matrices chaîne × chaîne du
`*_summary_confidences.json` : ipTM et PAE minimale pour chaque paire de chaînes prise
séparément. Ce sont elles, et non les scores globaux, que l'étage 4 utilise.

**`contact_probs`** — matrice résidu × résidu, de même forme que la PAE. La cellule (i, j)
donne la probabilité, estimée par le modèle, que les résidus i et j soient en contact — au
sens d'un seuil de distance fixé par le modèle, 8 Å pour AF3.

Pour une paire de chaînes A et B, nos scripts découpent le bloc de cette matrice qui croise
les résidus de A avec ceux de B, et en prennent la **valeur maximale** : c'est
`max_contact_prob`. Elle répond donc à « quel est le contact le plus confiant entre ces deux
chaînes ? », et à rien d'autre — ni combien de contacts, ni où.

En pratique elle sature vite et discrimine peu : dès qu'une paire présente un contact
plausible quelque part, la valeur monte près de 1, qu'il s'agisse d'une vraie interface ou de
bruit. À lire comme un contrôle de cohérence — une valeur basse accompagnée d'un ipSAE élevé
serait contradictoire — pas comme un critère de tri.

**`ranking_score`**, **`has_clash`**, **`fraction_disordered`** — scores globaux du fold,
repris tels quels dans `_complexes.tsv`. `fraction_disordered` est utile comme contrôle de
cohérence : une valeur élevée accompagnée d'un ipTM bas décrit un complexe que le modèle n'a
pas su assembler.

### 2.2 Statistiques calculées — étage ESMFold

`esmfold_find_complexes.py` produit 15 colonnes ; les trois premières sont celles de la
version d'origine, conservées pour compatibilité ascendante.

| Colonne | Définition |
|---|---|
| `PDB_File` | Nom du fichier |
| `Interface_Density_Pct` | % de résidus de l'appât en contact avec le partenaire |
| `Bait_Contact_Residues` | Nombre de résidus de l'appât en contact |
| `Target_Contact_Residues`, `Target_Density_Pct` | Idem côté partenaire |
| `Interface_pLDDT` | pLDDT moyen des résidus d'interface des deux chaînes |
| `Bait_Interface_pLDDT`, `Target_Interface_pLDDT` | Idem par chaîne |
| `Bait_Mean_pLDDT`, `Target_Mean_pLDDT` | pLDDT moyen de la chaîne entière |
| `Contact_Pairs` | Nombre de paires de résidus en contact |
| `Min_CA_Distance` | Distance CA–CA minimale entre les deux chaînes |
| `Bait_Len`, `Target_Len` | Longueurs |
| `Bait_Interface_pLDDT_Gain` | `Bait_Interface_pLDDT − Bait_Mean_pLDDT` — **métrique invalidée, §5.1** |

**Définition du contact à cet étage : CA–CA, seuil par défaut 4,5 Å.** Deux résidus sont dits
en contact si leurs carbones alpha sont à moins de 4,5 Å.

C'est une approximation grossière, et volontairement conservatrice. Deux CA à 4,5 Å
garantissent un contact de chaînes latérales, mais l'inverse est faux : deux résidus peuvent
très bien se toucher par leurs chaînes latérales avec des CA à 9 Å. Le seuil conventionnel
pour du CA–CA est d'ailleurs plutôt 8 Å — nous ne l'utilisons pas, pour les raisons du §5.2.

L'étage AF3 (§2.3) emploie une définition différente et plus fine : **atomes lourds à 5 Å**,
c'est-à-dire un vrai contact atomique. Les deux étages ne sont donc pas comparables sur les
comptes de contacts bruts. Ce changement est délibéré : le criblage ESMFold n'a qu'à trier
grossièrement, tandis que la géométrie AF3 est assez fiable pour supporter un critère
atomique.

**`Interface_Density_Pct`** vaut `contacts_appât / longueur_appât`. Le dénominateur étant
constant pour un appât donné, c'est une propriété de l'appât, pas de la paire. Elle est
utilisable comme **filtre d'inclusion**, jamais comme critère de classement (§5.1).

**`Bait_Interface_pLDDT_Gain`** répond à « la région de l'appât qui touche est-elle mieux
prédite que l'appât en moyenne ? ». L'idée était d'évacuer le biais de
`Interface_pLDDT`, qui mesure surtout si le partenaire est bien replié. **Cette métrique a été
développée puis invalidée** : elle est conservée dans la sortie à titre documentaire, et ne
doit pas servir à sélectionner des candidats. Voir §5.1 pour la mesure et la leçon.

### 2.3 Statistiques calculées — étage AF3

`afast_find_complexes.py` procède en trois temps pour chaque fold.

**1. Scorer chaque paire de chaînes séparément.** Un fold à 4 chaînes donne 6 paires, chacune
avec son ipSAE, son ipTM de paire, ses contacts. C'est le contenu de `_pairs.tsv`.

**2. Décider, paire par paire, s'il y a interface.** Les seuils ci-dessous donnent un `tier`
(`none` / `moderate` / `strong`) et un booléen `interface`.

**3. Assembler.** On construit un graphe dont les **sommets sont les chaînes** et les **arêtes
les paires déclarées en interface**, chaque arête portant son ipSAE comme poids. Un
« complexe » est un groupe de chaînes toutes reliées entre elles, directement ou
indirectement.

> Exemple. Quatre chaînes A, B, C, D. Si A–B et B–C sont en interface mais pas A–C, alors
> A, B et C forment **un seul** complexe de 3 chaînes : A tient à C par l'intermédiaire de B,
> même si A et C ne se touchent pas. Si D n'est en interface avec personne, elle est reportée
> comme non liée (`unbound`).

**Confiance d'un assemblage.** Un complexe ne tient que par ses liens les plus faibles : si
A–B vaut 0,6 mais B–C vaut 0,1, l'ensemble ABC ne vaut pas 0,6. On retient donc, parmi les
arêtes indispensables pour relier toutes les chaînes du complexe, celle de plus faible ipSAE
— c'est le **maillon faible**, reporté avec son score dans `weakest_link` et
`weakest_link_ipsae`. Quand plusieurs chemins existent, on garde le meilleur à chaque fois
avant de prendre le minimum, pour ne pas pénaliser un complexe à cause d'une arête redondante
et médiocre.

Colonnes correspondantes de `_complexes.tsv` : `chains`, `complexes`, `unbound`,
`all_assembled` (toutes les chaînes du fold dans un même complexe), `topology`,
`largest_complex_size`, `n_interfaces`, `weakest_link`, `weakest_link_ipsae`.

| Métrique | Origine | Lecture |
|---|---|---|
| `pair_iptm` | `chain_pair_iptm` | ipTM de cette paire seule. Dilué par la taille du complexe |
| `pair_pae_min` | `chain_pair_pae_min`, min des deux directions | Meilleure PAE inter-chaîne, en Å |
| `ipsae` | Calculée depuis la PAE complète | Voir ci-dessous |
| `ipsae_AtoB`, `ipsae_BtoA` | Idem, par direction | Une forte asymétrie est informative |
| `max_contact_prob` | `contact_probs` | Probabilité de contact la plus élevée de la paire |
| `atom_contacts`, `res_pairs` | Géométrie, atomes lourds à 5 Å | Nombre de contacts atomiques, de paires de résidus |
| `iface_res_A`, `iface_res_B` | Géométrie | Nombre de résidus de chaque chaîne à l'interface |
| `iface_plddt` | pLDDT | Moyenne sur les résidus d'interface des deux chaînes |
| `iface_pae` | PAE | Moyenne sur les paires de résidus en contact |
| `tier`, `interface` | Seuils ci-dessous | `none` / `moderate` / `strong`, et le booléen correspondant |

#### ipSAE

*interface predicted Structure Alignment Evaluation* (Dunbrack, 2025). C'est la métrique
centrale de l'étage 4.

**Le problème qu'il résout.** L'ipTM est bien restreint aux paires inter-chaînes (§2.1), mais
il moyenne sur *toutes* ces paires et normalise sur la longueur totale du complexe. Une
interaction réelle mais localisée — un motif court, une hélice qui s'arrime dans un sillon —
est donc noyée dans les milliers de paires de résidus qui ne se touchent pas, et plus le
partenaire est gros, plus elle est noyée. Les queues désordonnées, pour lesquelles le modèle
n'a aucune information, pénalisent le score alors qu'elles ne disent rien sur l'interaction.

**Le principe.** Ne considérer que les résidus pour lesquels le modèle a effectivement une
opinion, c'est-à-dire ceux dont la PAE avec l'autre chaîne passe sous un seuil
(`--pae_cutoff`, 10 Å par défaut), puis mesurer la qualité de l'alignement sur ceux-là
seulement.

**Le calcul.** Pour chaque résidu i de la chaîne A, on compte ses partenaires valides dans la
chaîne B, c'est-à-dire les résidus j tels que PAE(i, j) < seuil. Ce compte fixe une échelle de
distance d0 à la manière du TM-score :

```
L  = max(27, nombre de partenaires valides du résidu i)
d0 = max(1,0 ; 1,24 · ∛(L − 15) − 1,8)
tm = 1 / (1 + (PAE(i,j) / d0)²)
```

Le score du résidu i est la moyenne des `tm` sur ses partenaires valides. Le score de la
direction A→B est le **maximum** sur les résidus i. `ipsae` retient le maximum des deux
directions.

**Conséquences pratiques de cette définition.**

- Le maximum sur les résidus fait que le score est porté par **le meilleur résidu de la
  chaîne**. Un ipSAE élevé signale donc un point d'ancrage confiant, pas une interface
  étendue. C'est voulu, mais il faut le savoir : `ipsae` et `iface_res_A/B` répondent à deux
  questions différentes.
- Un résidu sans aucun partenaire valide contribue zéro. Si **aucun** résidu ne passe le
  seuil, l'ipSAE vaut exactement 0. C'est le cas le plus fréquent dans un criblage.
- Le score est insensible à la longueur du partenaire, contrairement à l'ipTM.
- L'asymétrie est réelle et informative : une chaîne peut être bien placée par rapport à
  l'autre sans réciproque.

**Échelle de lecture.**

| ipSAE | Lecture |
|---|---|
| > 0,5 | Fort. À confirmer par l'ipTM de paire et la reproductibilité entre modèles |
| 0,35–0,5 | À examiner. Un patch confiant, qui peut être réel ou fortuit |
| < 0,35 | Indiscernable du bruit tant que la reproductibilité n'est pas vérifiée (§5.3) |
| 0 | Aucun résidu ne passe le seuil de PAE. Preuve d'absence faible (§5.3, corollaire) |

Dans un criblage, la distribution attendue est très déséquilibrée : **une large majorité de
zéros, une minorité de valeurs intermédiaires, et une poignée de scores forts**. C'est le
comportement normal de la métrique sur un jeu où presque toutes les paires testées
n'interagissent pas — un criblage qui produirait beaucoup de scores élevés devrait faire
soupçonner un problème de seuils ou de nommage de chaînes avant d'être interprété.

#### Appel d'interface

Seuils réglables en ligne de commande :

| Option | Défaut | Rôle |
|---|---|---|
| `--min_ipsae` | 0.3 | ipSAE pour une interface « modérée » |
| `--strong_ipsae` | 0.5 | ipSAE pour une interface « forte » |
| `--min_pair_iptm` | 0.5 | Seuil d'ipTM de paire |
| `--min_res_contacts` | 5 | Minimum de paires de résidus en contact |
| `--pae_cutoff` | 10 | Seuil PAE de l'ipSAE, Å |
| `--dist_cutoff` | 5.0 | Seuil de contact atomes lourds, Å |

**L'ipTM de paire seul ne peut pas déclarer une interface** lorsque l'ipSAE est disponible :
il est trop sensible à la taille du complexe (§2.1) pour servir de critère unique.

### 2.4 Analyse par région

`--region [LABEL=]NOM:DÉBUT-FIN`, répétable, restreint le calcul à une plage de résidus d'une
chaîne nommée : l'ipSAE est recalculé à partir des **seules lignes PAE de cette région**.
Quatre colonnes par région : `<label>_len`, `_iface_res`, `_frac`, `_ipsae`.

Utilité : quand l'appât est largement désordonné, l'ipSAE calculé sur la chaîne entière
mélange un éventuel site de liaison structuré et le drapage des queues. Comme le score prend
le maximum sur les résidus, il suffit d'un résidu de queue bien placé par hasard pour masquer
l'absence de signal ailleurs — et réciproquement. Restreindre aux blocs permet de savoir d'où
vient le signal, et de classer les hits **par mode de liaison plutôt que par intensité**
(§5.5).

`--dump_iface` écrit en complément les numéros de résidus en contact de chaque côté, pour
chaque paire. À lire conjointement avec les ipSAE de région : beaucoup de contacts avec un
ipSAE nul est la signature du drapage (§5.6).

### 2.5 Fichiers de sortie

| Fichier | Contenu |
|---|---|
| `<prefix>_pairs.tsv` | Une ligne par paire de chaînes et par fold |
| `<prefix>_complexes.tsv` | Une ligne par fold : chaînes, complexes formés, topologie, maillon faible, scores globaux |
| `<prefix>_pair_consensus.tsv` | Une ligne par paire de protéines, agrégée sur tous les folds où elle apparaît |
| `<prefix>_interface_residues.tsv` | Avec `--dump_iface` |

Un rapport `SKIPPED` liste en fin d'exécution tout dossier n'ayant produit aucune ligne, avec
la raison.

Avec `--all_samples`, chaque `seed-*_sample-*` est scoré en plus du modèle retenu, et les
colonnes de support rapportent la fraction de modèles qui retrouvent l'interface. C'est le
contrôle de reproductibilité le plus direct ; il est nettement plus lent.

---

## 3. Ce que l'analyse initiale ne permettait pas

**a) Pas de résolution par paire de chaînes.** `find_bait_contacts.py` renvoyait un unique
compte de contacts par fold. Suffisant pour un dimère, inexploitable dès trois chaînes, où la
question est *quelles* chaînes forment un complexe.

Ce point n'est pas cosmétique : dans ce jeu, une paire qui donne ipSAE 0,565 (§2.3) avec 15
modèles sur 15 d'accord tombe à ipSAE 0 lorsqu'une troisième chaîne est ajoutée au fold, alors
que cette troisième chaîne n'interagit elle-même avec aucune des deux autres. Elle ne
concurrence donc rien : sa seule présence dégrade la prédiction.
→ **Un fold multi-chaînes négatif n'est pas une preuve d'absence d'interaction.** Toute paire
qui compte doit être repliée seule.

**b) Une métrique de tri indépendante du partenaire.** La version d'origine de
`esmfold_find_complexes.py` calculait `Interface_Density_Pct` (§2.2) et s'en servait à la fois
comme filtre et comme critère de classement. Le numérateur varie, mais le dénominateur est
constant : la métrique est une propriété de l'appât seul. Son pouvoir de classement est nul
(§5.1).

---

## 4. Corrections apportées

### 4.1 Parallélisation

Le script était mono-thread et chaque fold exige la lecture de la matrice PAE complète (§2.1).
Ajout de `-w/--workers` (`ProcessPoolExecutor` sur les dossiers), défaut `-w 1`.

Vérifié : sorties `-w 1` et `-w 4` **identiques octet pour octet**, ordre des lignes compris.

Mesure sur 2 062 folds, 48 cœurs : **3 min 12 s** de wall-clock, 76 Go de pointe. Le script
SLURM exporte `OMP_NUM_THREADS=1` et ses équivalents — sans cela numpy ouvre ses propres
threads dans chacun des processus et le nœud est sursouscrit, ce qui est plus lent que le
mono-thread.

### 4.2 Régions et résidus d'interface

Ajout de `--region` (répétable) et `--dump_iface`, décrits au §2.4.

Vérifié : les 22 colonnes d'origine de `_pairs.tsv` sont identiques avec ou sans régions ;
`_complexes.tsv` et `_pair_consensus.tsv` sont inchangés.

> **Piège.** Sans `-s`, les chaînes prennent le nom du dossier (`A`, `B`) et
> `--region bait:151-210` ne matche rien, silencieusement — toutes les colonnes de région
> sortent à zéro. Les feuilles de folds sont obligatoires dès qu'on utilise `--region`.

### 4.3 Paramètres en ligne de commande (`esmfold_find_complexes.slurm`)

Le script passait `-i`, `-o` et `--workers` en dur. Ajout de `-d` (distance), `-p` (densité
minimale), `-s` (colonne de tri) et `-l` (pLDDT d'interface minimal), tous avec les mêmes
valeurs par défaut que le script Python — les commandes existantes sont inchangées. Les
paramètres effectifs sont imprimés en tête du log, ce qui permet de savoir quel seuil a
produit quel fichier.

---

## 5. Validations

Toutes les validations ci-dessous portent sur un criblage réel : ~105 000 protéines à l'étage
ESMFold, 2 062 candidats confirmés par AF3, dont un seul partenaire s'est révélé solide. Ce
jeu sert de référence parce qu'il est, à notre connaissance, le seul où **tous** les candidats
du filtre ont été repliés : la vérité terrain de l'étage 3 est complète, ce qui permet
d'évaluer l'étage 2 sans biais de sélection.

### 5.1 Aucune métrique ESMFold ne classe utilement

Corrélation de Spearman des métriques de l'étage 2 (§2.2) contre l'ipSAE de l'étage 3 (§2.3),
et AUC pour séparer les folds à ipSAE ≥ 0,35.

| Métrique | rho | p | AUC |
|---|---|---|---|
| `Bait_Interface_pLDDT_Gain` | +0,008 | 0,73 | 0,575 |
| `Interface_Density_Pct` | +0,021 | 0,34 | 0,374 |
| `Interface_pLDDT` | −0,040 | 0,07 | 0,442 |
| `Contact_Pairs` | +0,007 | 0,75 | 0,322 |

Aucune n'atteint un rho de 0,05 en valeur absolue. Les AUC inférieures à 0,5 signalent une
métrique qui classe légèrement à l'envers — là encore, du bruit.

`Interface_pLDDT` échoue pour une raison identifiable : il corrèle à **rho = +0,91 avec le
pLDDT moyen du partenaire**. Il mesure si le partenaire est bien replié, pas si l'interface
est réelle.

`Bait_Interface_pLDDT_Gain` avait été développée pour corriger ce défaut, et elle a d'abord
paru excellente — mais sur un échantillon de 9 protéines seulement, dont un seul vrai positif :
rho **+0,728** (p = 0,030), le vrai positif remontant au rang 37/2062 et les échecs AF3
tombant aux rangs 1592–1934. Une liste de 74 candidats prioritaires en a été tirée.

Sur les 2 062, le même calcul donne rho **+0,008**. La liste de 74 contenait 1 vrai positif
(1,4 %) pour un taux de base de 1,45 % — enrichissement nul. Elle a été abandonnée, et la
métrique n'est conservée dans la sortie qu'à titre documentaire (§2.2).

> **Leçon.** Avec n = 9 dont un seul vrai positif, l'intervalle de confiance sur rho couvre
> presque tout [−1, 1]. Un rho de +0,72 sur un échantillon de cette taille, choisi de façon
> non aléatoire, n'est pas un résultat. Une métrique de tri doit être validée sur un
> échantillon indépendant et suffisant avant de servir à sélectionner des folds. À défaut :
> entraîner sur une moitié, tester sur l'autre.

**Conséquence pratique.** L'étage ESMFold est un filtre d'inclusion, pas un classement. Les
candidats qu'il retient doivent être repliés sans présélection par score, ou bien la sélection
doit se faire sur une hypothèse biologique explicite.

### 5.2 Seuil de contact : 4,5 Å contre 8 Å

8 Å est le seuil CA–CA conventionnel, 4,5 Å une valeur serrée plus proche d'un seuil
atomes lourds. Les deux ont été calculés sur tout le criblage (`-d 8.0 -p 0`).

| | rho du gain (n = 9) | rang du vrai positif, sans filtre | avec densité ≥ 10 % |
|---|---|---|---|
| **4,5 Å** | +0,728 | **4 843 / 105 430 (4,6 %)** | **37 / 2 062 (1,8 %)** |
| 8 Å | +0,850 | 12 941 / 105 430 (12,3 %) | 1 808 / 11 471 (15,8 %) |

Le rho monte à 8 Å, mais il ne mesure que l'ordre *à l'intérieur* des 9 points de calibration ;
la séparation d'avec le fond se dégrade d'un facteur 2,7. Cause : à 8 Å, les résidus de seconde
couche et les queues désordonnées entrent dans l'ensemble « interface » et diluent le signal.
Mesuré sur données simulées, le gain chute d'un facteur 5 (+18,8 → +3,9) quand on passe de 4,5
à 8 Å sur un appât dont un segment ordonné s'arrime et dont les queues passent à proximité.

Chevauchement des deux classements : **8/100** sur le top 100, 80/500 sur le top 500,
rho = +0,55 sur tout le protéome. Ce ne sont pas deux réglages d'une même métrique mais deux
métriques différentes.

**Décision : 4,5 Å par défaut.** Le jeu à 8 Å reste utile comme filtre d'inclusion plus large
(11 471 protéines au-dessus de 10 % contre 2 062) si l'on veut repêcher des interfaces que
4,5 Å manque entièrement.

*Note : le §5.1 ayant invalidé le gain, cette comparaison ne sert plus au classement ; elle
reste valable pour dimensionner le filtre.*

### 5.3 Plancher de bruit de l'ipSAE

Quatre paralogues quasi identiques, repliés contre le même appât, donnent
ipSAE 0,317 / 0,167 / 0,155 / 0,112 — un facteur 3 pour ce qui est fonctionnellement la même
protéine. **Un ipSAE sous ~0,35 avec peu de modèles d'accord est indiscernable du bruit.**

À l'inverse, la stabilité d'une valeur à l'intérieur d'un groupe de séquences à 90–99 %
d'identité (observée ailleurs dans le même jeu : neuf séquences entre 0,384 et 0,450) n'est
*pas* une signature de bruit pur. Elle indique une interface reproductible, qui peut rester de
faible confiance globale.

**Corollaire.** Un ipSAE nul est une **preuve d'absence faible**. Dans ce jeu, plusieurs
interactions documentées dans la littérature ressortent à 0. Ne pas conclure à l'absence
d'interaction sur un seul fold négatif.

### 5.4 ipTM de paire contre ipSAE

Parmi 30 folds à ipSAE ≥ 0,35, l'ipSAE seul ne discrimine pas : la seule paire qui s'est
révélée solide est à 0,565–0,571, mais trois autres sont entre 0,52 et 0,54. L'ipTM de paire
(§2.1) les sépare nettement : 0,62–0,63 pour la vraie paire, 0,28–0,46 pour les 28 autres.

Un ipSAE élevé avec un ipTM de paire bas est la signature d'un **petit patch localement
confiant au sein d'une interface qui, dans son ensemble, ne l'est pas** — exactement ce que
le maximum sur les résidus de l'ipSAE (§2.3) met en avant et ce que la moyenne de l'ipTM
dilue (§2.1). Lire les deux ensemble.

### 5.5 Décomposition par région

Testé sur 9 folds d'un appât de 302 résidus largement désordonné (pLDDT moyen 36,4) dont un
seul bloc de 60 résidus est replié (pLDDT 57–66). Trois régions déclarées (§2.4) : le bloc
replié, la queue N-terminale, la queue C-terminale.

| Fold | ipSAE total | bloc replié | N-term | C-term |
|---|---|---|---|---|
| vrai positif (isoforme longue) | 0,5709 | **0,5709** | 0 | 0 |
| vrai positif | 0,5652 | **0,5652** | 0 | 0 |
| 6 négatifs | 0,069–0,317 | **0** | 0,069–0,317 | 0 |
| 1 négatif | 0,0141 | 0 | 0 | 0 |

Chaque fold met tout son signal dans **un seul** bloc. Pour les vrais positifs, le score
restreint au bloc replié **égale exactement** le score complet : comme l'ipSAE prend le
maximum sur les résidus (§2.3), cela signifie que le résidu le mieux prédit de toute la chaîne
s'y trouve. Pour les négatifs, le bloc replié tombe à zéro net et le signal vient de la queue
N-terminale.

L'ipSAE total ne séparait pas ces deux groupes (0,57 contre 0,32, un facteur deux sur une
échelle continue). Décomposé, c'est 0,57/0 contre 0/0,32 : **deux modes de liaison distincts,
pas deux intensités du même**.

Dans les 9 folds, l'ipSAE total est porté par la direction appât→partenaire, la même que le
score restreint : la comparaison est à périmètre égal.

Statut : 9 folds dont 2 positifs. C'est le même ordre de grandeur que l'échantillon qui a
produit la métrique invalidée du §5.1, donc **non démontré**. Deux différences toutefois : le
découpage vient du profil pLDDT et non d'un ajustement sur les ipSAE ; et le résultat est
qualitatif (zéro contre non-zéro) plutôt qu'une corrélation. À valider à grande échelle.

### 5.6 Contacts et confiance sont deux choses

`<label>_iface_res` compte les résidus à moins du seuil géométrique ; `<label>_ipsae` ne
retient que ceux dont la PAE passe sous le seuil (§2.3). Cas observé :

| Bloc de l'appât | contacts | ipSAE | PAE min | % des paires de résidus sous 10 Å |
|---|---|---|---|---|
| N-term | 29/40 | 0,0688 | 6,6 | 0,43 % |
| bloc replié | 0/60 | 0 | 27,0 | 0 % |
| C-term | **53/92** | **0** | 15,5 | **0 %** |

La dernière colonne porte sur toutes les paires (résidu du bloc, résidu du partenaire) de la
sous-matrice PAE correspondante, pas sur les seules paires en contact : c'est la proportion de
celles pour lesquelles le modèle a une opinion exploitable par l'ipSAE (§2.3).

Le bloc C-terminal compte donc 53 résidus posés contre la surface du partenaire **sans qu'une
seule** paire ne passe le seuil de PAE — aucune confiance sur leur position relative.
**Beaucoup de contacts avec un ipSAE nul = drapage de queue désordonnée**, à filtrer. Les deux
colonnes doivent être lues ensemble.

### 5.7 Irreproductibilité résidu par résidu

Contrôle interne : **deux folds indépendants de la même interaction**, obtenus avec deux
entrées de séquence à 96 % d'identité pour le partenaire (ipSAE 0,565 et 0,571). On compare
les listes de résidus d'interface d'un fold à l'autre.

| | résidus d'interface, fold 1 | fold 2 | communs | Jaccard |
|---|---|---|---|---|
| côté partenaire (replié) | 101 | 92 | 77 | **0,66** |
| côté appât (désordonné) | 75 | 81 | 42 | **0,37** |

La surface du partenaire replié est reproductible, celle de l'appât désordonné ne l'est pas.
**Les interfaces d'un appât désordonné se comparent par blocs, jamais résidu par résidu** : le
bruit interne à une vraie interaction y est aussi élevé que l'écart entre deux partenaires
différents.

---

## 6. Utilisation

### Étage 2 — criblage ESMFold

```bash
for B in bin_1-500aa bin_501-1000aa bin_1001-1500aa bin_1501-2000aa bin_2001-2500aa; do
  sbatch esmfold_find_complexes.slurm \
    -i "<racine>/${B}_split_chunks/esmfold_results" \
    -o "successful_complexes_${B}.txt"
done
```

| Option | Défaut | Rôle |
|---|---|---|
| `-d` | 4.5 | Seuil de contact CA–CA, Å (§5.2) |
| `-p` | 10.0 | Densité d'interface minimale, % |
| `-s` | `bait_gain` | Colonne de tri |
| `-l` | 0 | pLDDT d'interface minimal |

Les candidats retenus alimentent la feuille de folds de l'étage 3.

### Étage 4 — analyse des folds AF3

```bash
sbatch afast_find_complexes.slurm \
    -i outputs/completed \
    -s feuille1.tsv -s feuille2.tsv \
    -o resultats \
    -r \
    -R core=bait:151-210 -R nterm=bait:1-40 -R cterm=bait:211-302
```

| Option | Rôle |
|---|---|
| `-i` | Dossier des folds terminés |
| `-s` | Feuille de folds ; répétable, une par feuille |
| `-o` | Préfixe de sortie |
| `-r` | `--dump_iface` (§2.4) |
| `-R` | `--region`, répétable, `[LABEL=]NOM:DÉBUT-FIN` (§2.4) |
| `-m` | `--merge_identical` |
| `-a` | `--all_samples` (§2.5) ; nettement plus lent |

Le nombre de workers suit `--cpus-per-task` : ne modifier que celui-là, les deux restent
cohérents automatiquement.

Dimensionnement vérifié : 48 cœurs, 750 Go demandés, 76 Go utilisés, 3 min pour 2 062 folds.
La mémoire est le facteur limitant quand on monte en workers ; si des processus sont tués
(OOM), réduire `--cpus-per-task` plutôt qu'augmenter la mémoire. Au-delà, c'est le système de
fichiers qui plafonne, pas les cœurs.

### Vérifications à chaque exécution

1. `WARNING: multimer_name '...' appears more than once` — un nom en double signifie qu'un
   fold en a écrasé un autre avant repliement (§1, « Feuille de folds »).
2. `NOTE: one ... aa sequence is in the sheet under N names` — isoformes identiques ;
   `--merge_identical` pour les regrouper.
3. Le rapport `SKIPPED` en fin de sortie : tout dossier sans résultat, avec sa raison.
4. Avec `-R`, que les colonnes `<label>_*` ne sont pas **toutes** à zéro. `--region` désigne
   sa cible par le **nom de protéine** de la chaîne (`-R core=bait:151-210` cherche une chaîne
   nommée `bait`), et ce nom vient de la feuille de folds. Sans `-s`, les chaînes s'appellent
   `A`, `B`… : aucune région ne correspond, et toutes les colonnes sortent à zéro sans le
   moindre message d'erreur. Le symptôme est identique à « aucune interface dans cette
   région », d'où la confusion possible — vérifier d'abord que `-s` est bien là, puis que le
   nom passé à `-R` est bien celui qui apparaît dans la colonne `protein_A`/`protein_B` de
   `_pairs.tsv` (§4.2).

---

## 7. Recommandations de méthode

Résumé opérationnel des validations ci-dessus.

- **Replier chaque paire qui compte séparément.** Un fold à 3 ou 4 chaînes qui ne forme pas de
  complexe ne dit rien sur les paires qu'il contient (§3a).
- **Ne pas trier les candidats de l'étage 2 par score.** Aucune métrique ESMFold testée n'a de
  pouvoir prédictif (§5.1). Soit replier tout ce que le filtre retient, soit sélectionner sur
  une hypothèse biologique explicite.
- **Valider toute nouvelle métrique de tri hors échantillon**, sur un jeu de taille suffisante,
  avant de l'utiliser (§5.1).
- **Lire ipSAE et ipTM ensemble.** ipSAE haut + ipTM bas = patch localement confiant dans un
  complexe non confiant (§5.4).
- **Lire contacts et ipSAE ensemble.** Beaucoup de contacts + ipSAE nul = drapage de queue
  désordonnée (§5.6).
- **Ne pas conclure à l'absence d'interaction sur un fold négatif** (§5.3).
- **Pour un appât désordonné, déclarer des régions** couvrant toute la chaîne et comparer par
  blocs, pas résidu par résidu (§5.5, §5.7).
- **Confirmer les candidats retenus avec `--all_samples`.** Un vrai positif de ce jeu est à
  15/15 modèles ; un candidat à 2/15 est du bruit reproductible.
