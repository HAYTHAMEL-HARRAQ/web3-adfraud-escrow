# Rapport du modèle de risque de fraude

Généré par `python -m adguard.model`. Tous les chiffres ci-dessous proviennent de mondes
synthétiques que le modèle n'a jamais vus pendant l'entraînement. Les seuils ont été choisis sur
des mondes de validation distincts. L'entraînement et la validation utilisent des étiquettes
comportant 1 % d'erreurs aléatoires (revue manuelle imparfaite) ; les métriques de test utilisent
les vraies étiquettes du simulateur.

## Données

| Jeu | Mondes | Demandes | Part de fraude |
|---|---|---|---|
| Entraînement | 8 | (non notées) | |
| Validation (calibration + seuils) | 3 | 3764 | 31,5 % |
| Test | 3 | 4504 | 32,9 % |
| Difficile (fraude furtive, anneaux plus déguisés) | 2 | 3066 | 36,1 % |

Chaque monde a sa propre graine aléatoire, son nombre de portefeuilles honnêtes (de 1 500 à 4 000)
et son niveau de « furtivité » de la fraude (0 = fraude de manuel, 0,8 = les fraudeurs rendent
aléatoires les délais, les montants et les éditeurs).

## Seuils du séquestre (choisis en validation)

* **Approuver** si le risque < **0,0571** (571 pb) : au plus
  3 % de la fraude de validation serait payée automatiquement.
* **Bloquer** si le risque ≥ **0,9730** (9730 pb) : au moins
  99 % des demandes de validation bloquées étaient frauduleuses.
* Entre les deux, la demande part en **période de contestation**.

## Mondes de test

| Modèle | ROC-AUC | PR-AUC | Rappel à 1 % de FPR | Fraude payée auto. | Honnêtes payés auto. | Honnêtes en contestation | Honnêtes bloqués |
|---|---|---|---|---|---|---|---|
| Baseline à règles (CTR, vitesse, volume) | 0,806 | 0,583 | 0,071 | 0,0 % | 0,0 % | 100,0 % | 0,0 % |
| Régression logistique, comportement seul | 0,984 | 0,973 | 0,894 | 0,3 % | 56,9 % | 43,0 % | 0,2 % |
| Gradient boosting, comportement seul | 0,996 | 0,992 | 0,950 | 0,5 % | 83,8 % | 16,1 % | 0,1 % |
| Gradient boosting, comportement + financement + graphe | 0,998 | 0,997 | 0,969 | 0,1 % | 82,0 % | 17,9 % | 0,1 % |

| Type de demande | Demandes | Approuvées | Période de contestation | Bloquées |
|---|---|---|---|---|
| honnête | 3020 | 82,0 % | 17,9 % | 0,1 % |
| ferme de clics | 708 | 0,0 % | 0,0 % | 100,0 % |
| bot | 63 | 0,0 % | 0,0 % | 100,0 % |
| ferme d'airdrop Sybil | 548 | 0,0 % | 0,7 % | 99,3 % |
| Sybil furtif | 165 | 1,2 % | 67,3 % | 31,5 % |

## Mondes difficiles

| Modèle | ROC-AUC | PR-AUC | Rappel à 1 % de FPR | Fraude payée auto. | Honnêtes payés auto. | Honnêtes en contestation | Honnêtes bloqués |
|---|---|---|---|---|---|---|---|
| Baseline à règles (CTR, vitesse, volume) | 0,637 | 0,458 | 0,038 | 0,0 % | 0,0 % | 100,0 % | 0,0 % |
| Régression logistique, comportement seul | 0,948 | 0,916 | 0,586 | 0,9 % | 56,7 % | 43,3 % | 0,0 % |
| Gradient boosting, comportement seul | 0,992 | 0,985 | 0,884 | 0,9 % | 83,9 % | 16,1 % | 0,0 % |
| Gradient boosting, comportement + financement + graphe | 0,995 | 0,990 | 0,912 | 0,4 % | 82,0 % | 18,0 % | 0,0 % |

| Type de demande | Demandes | Approuvées | Période de contestation | Bloquées |
|---|---|---|---|---|
| honnête | 1959 | 82,0 % | 18,0 % | 0,0 % |
| ferme de clics | 408 | 0,0 % | 21,1 % | 78,9 % |
| bot | 22 | 0,0 % | 27,3 % | 72,7 % |
| ferme d'airdrop Sybil | 224 | 0,0 % | 0,0 % | 100,0 % |
| Sybil furtif | 453 | 0,9 % | 53,4 % | 45,7 % |

![Courbes précision-rappel](img/pr_curves.png)

![Importance des caractéristiques](img/feature_importance.png)

Caractéristiques les plus importantes (importance par permutation) : iet_med_log, pub_cvr, n_publishers, cvr, sibling_amount_cv, fund_to_first_event_h, n_impr_log, c2v_med_log.

## Lecture honnête

* Les mondes synthétiques sont construits par le même auteur que le modèle : les scores absolus
  sont donc optimistes. Ce que l'expérience montre vraiment, c'est la valeur *relative* des
  caractéristiques de graphe : comparez les lignes « comportement seul » avec la ligne graphe,
  surtout sur les mondes difficiles.
* La baseline à règles ne donne que quelques valeurs de score distinctes : avec les mêmes règles de
  choix des seuils, elle envoie toutes les demandes en contestation.
* Les anneaux Sybil furtifs financés via des exchanges sont le point le plus faible. Leur graphe de
  financement ressemble à celui d'utilisateurs ordinaires, donc le modèle s'appuie sur la jeunesse,
  la faible activité et la réutilisation de scripts.
* Les seuils arbitrent entre le temps d'attente des utilisateurs honnêtes (période de contestation)
  et la fraude qui passe. Ils sont fixés par campagne dans le séquestre : un annonceur peut donc
  choisir une politique plus stricte ou plus souple.
* Des données réelles demanderaient de gérer le bruit d'étiquetage, de surveiller la dérive et de
  réentraîner périodiquement.
