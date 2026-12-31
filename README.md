<img src="docs/animation.svg" width="100%" alt="Un graphe de portefeuilles révèle un anneau financé par une seule source ; ses demandes sont bloquées par le séquestre tandis que les demandes honnêtes sont payées.">

# Détection de la fraude publicitaire décentralisée par analyse de graphes Web3 et séquestre intelligent

> **Conception et développement d'un système de détection de la fraude publicitaire décentralisée couplant l'analyse de graphes Web3 et un séquestre intelligent (Smart Contract Escrow) sur Ethereum Sepolia**
>
> *Design and Development of a Web3 Graph Analytics and Smart Contract Escrow System for Decentralized Ad Fraud Detection*

Les régies publicitaires décentralisées, les programmes d'affiliation on-chain et les campagnes de
quêtes ou d'airdrops Web3 perdent une partie de leur budget à cause des fermes de clics, des bots
d'impressions ou de conversions et des réseaux de portefeuilles Sybil. Ce projet est un prototype
complet qui rend le paiement lui-même sensible à la fraude :

1. **Couche d'événements on-chain.** Des contrats Solidity enregistrent les impressions, les clics,
   les conversions et les demandes de récompense.
2. **Analyse de graphes off-chain.** Un pipeline Python reconstruit le graphe d'interaction
   (portefeuilles, éditeurs, campagnes, financeurs, horodatages) à partir des données de la chaîne,
   extrait des caractéristiques structurelles et temporelles et attribue à chaque demande un score
   de risque grâce à un modèle de gradient boosting calibré.
3. **Séquestre sensible à la fraude.** Le score parvient au séquestre sous la forme d'une signature
   EIP-712 émise par un oracle de risque. Sous le seuil d'approbation de la campagne, la récompense
   est versée immédiatement ; au-dessus du seuil de blocage, elle est refusée et le budget est
   libéré ; entre les deux, la demande attend dans une **période de contestation** (challenge window)
   pendant laquelle l'annonceur peut la contester.

L'ensemble fonctionne de bout en bout sur une chaîne locale en une seule commande, et les contrats
se déploient sur **Ethereum Sepolia** (réseau de test uniquement).

## Architecture

```mermaid
flowchart LR
    subgraph Acteurs
        W[Portefeuilles<br/>utilisateurs honnêtes, bots, Sybils]
        P[Éditeurs<br/>sites, dApps, pages de quêtes]
        A[Annonceur]
    end
    subgraph Ethereum["Ethereum (Sepolia / local)"]
        R[AdEventRegistry<br/>impressions · clics · conversions]
        E[FraudAwareEscrow<br/>budgets · demandes · période de contestation]
    end
    subgraph Offchain["Moteur de risque off-chain (Python)"]
        I[Indexeur<br/>logs AdEvent + ClaimSubmitted<br/>transferts d'ETH de financement]
        G[Graphe d'interaction<br/>portefeuille · éditeur · campagne · financeur]
        F[34 caractéristiques<br/>comportement · financement · graphe]
        M[GBM calibré<br/>score de risque 0–10 000 pb]
        O[Oracle de risque<br/>signataire EIP-712 + keeper]
    end
    D[Tableau de bord<br/>FastAPI + Cytoscape]

    P -- lots du SDK / reporter --> R
    W -- recordConversion --> R
    A -- createCampaign + budget --> E
    W -- submitClaim --> E
    R -- logs --> I
    E -- logs --> I
    I --> G --> F --> M --> O
    O -- settleClaim(score, signature) --> E
    O -- finalizeClaim après la période --> E
    A -- disputeClaim pendant la période --> E
    I --> D
    O --> D
```

### Machine à états du séquestre

```mermaid
stateDiagram-v2
    [*] --> Pending: submitClaim (conversion on-chain requise, une par portefeuille et par campagne, récompense réservée)
    Pending --> Approved: score < approveBelow → payée
    Pending --> Rejected: score ≥ blockAtOrAbove → réserve rendue au budget
    Pending --> Challenged: entre les deux → ouverture de la période
    Challenged --> Rejected: l'annonceur conteste pendant la période
    Challenged --> Approved: l'arbitre approuve, ou n'importe qui finalise après la période
    Challenged --> Rejected: l'arbitre rejette
```

## Contrats intelligents (`contracts/`)

| Contrat | Rôle |
|---|---|
| `AdEventRegistry.sol` | Les éditeurs s'enregistrent eux-mêmes. Des reporters de confiance (serveurs publicitaires ou relais de SDK éditeur) envoient jusqu'à 500 `AdEvent` par transaction ; un portefeuille peut aussi enregistrer sa propre conversion. Les horodatages de plus de 7 jours ou en avance de plus de 5 minutes sont refusés. Seuls les compteurs de conversions sont stockés, car le séquestre en a besoin ; tout le reste vit dans les logs d'événements, lus par l'indexeur. |
| `FraudAwareEscrow.sol` | Détient les budgets des annonceurs. Chaque campagne fixe sa récompense, `approveBelow`, `blockAtOrAbove` (en points de base) et sa période de contestation. Une demande exige une conversion enregistrée et réserve la récompense. `settleClaim` accepte un `RiskAssessment(claimId, riskScore, modelVersion, deadline)` EIP-712 signé par l'oracle de risque et relayé par n'importe qui. Les signatures sont liées à la chaîne et au contrat, expirent et ne peuvent pas être rejouées. Protection contre la réentrance, erreurs personnalisées, OpenZeppelin 5. |

23 tests Hardhat couvrent le contrôle d'accès, les bornes d'horodatage, la taille des lots, la
comptabilité des budgets, les trois issues du règlement et les deux bornes des seuils, les
contestations pendant et après la période, l'arbitrage anticipé, les signatures falsifiées,
altérées, expirées, destinées à une autre chaîne ou à un autre contrat, ou rejouées, la rotation de
la clé de l'oracle, et l'égalité entre le condensé calculé on-chain et celui calculé off-chain.

## Moteur de risque off-chain (`offchain/adguard/`)

| Module | Rôle |
|---|---|
| `simulate.py` | Écosystème publicitaire Web3 synthétique avec fraude injectée : **fermes de clics** (éditeur complice, travail par équipes, CTR élevé, portefeuilles financés ensemble), **bots** (minuterie fixe, conversions quelques secondes après le clic), **fermes d'airdrop Sybil** (financement en chaîne de « peeling », même script de quête exécuté portefeuille après portefeuille) et **Sybils furtifs** (financés via des exchanges, délais d'allure humaine, navigation leurre). Des cas honnêtes trompeurs rendent la tâche réaliste : hot wallets d'exchanges qui financent des milliers d'utilisateurs, multi-portefeuilles familiaux, afflux de nouveaux portefeuilles après un influenceur, gros utilisateurs et vrais chasseurs d'airdrops. 1 % des étiquettes d'entraînement sont volontairement fausses. |
| `features.py` | 34 caractéristiques calculées **à l'instant de la demande** (aucune information du futur) : comportement (CTR, taux de conversion, régularité entre événements, délai clic → conversion, rafales, entropie horaire), graphe de financement (degré du financeur, indicateur de hub, portefeuilles frères financés dans les mêmes 3 h, uniformité des montants, profondeur de financement, âge du portefeuille) et contexte du graphe (taille du cluster de financement, demandes simultanées du cluster, synchronisation avec d'autres portefeuilles, scripts d'action dupliqués, concentration et CTR de l'éditeur). |
| `model.py` | Entraîne sur 8 mondes, calibre (isotonique) et choisit les seuils du séquestre sur 3 mondes de validation, puis évalue sur 3 mondes de test et 2 mondes « difficiles » jamais vus à l'entraînement. Compare une baseline à règles, une régression logistique et un gradient boosting avec et sans caractéristiques de graphe. |
| `chain.py` | Indexeur des logs `AdEvent` / `ClaimSubmitted` et des transferts d'ETH de financement (parcours des blocs en local, API Etherscan sur Sepolia) et signataire EIP-712. |
| `oracle.py` | Service temps réel : note les nouvelles demandes, signe et relaie `settleClaim`, finalise les périodes de contestation expirées, tient un journal d'audit avec des raisons en clair. |
| `demo.py` | Rejoue une campagne simulée de 3 jours sur une chaîne locale avec temps accéléré : 1 100 portefeuilles, plus de 900 transferts de financement, environ 42 000 événements publicitaires et environ 500 demandes notées en direct. |
| `dashboard.py` | Budgets des campagnes, demandes avec risque et raisons, décisions du séquestre et graphe interactif de financement et d'interaction. |

## Résultats

Évaluation hors ligne sur des mondes jamais vus par le modèle (rapport complet :
[`docs/model_report.md`](docs/model_report.md)).

| Modèle | PR-AUC test | PR-AUC difficile | Rappel à 1 % de FPR (difficile) | Fraude bloquée directement (difficile) |
|---|---|---|---|---|
| Règles (CTR, vitesse, volume) | 0,583 | 0,458 | 0,04 | – |
| Régression logistique, comportement seul | 0,973 | 0,916 | 0,59 | 35,8 % |
| Gradient boosting, comportement seul | 0,992 | 0,985 | 0,88 | 52,9 % |
| **Gradient boosting, comportement + financement + graphe** | **0,997** | **0,990** | **0,91** | **69,5 %** |

Avec les seuils choisis en validation (approbation < 5,7 %, blocage ≥ 97,3 %), le modèle à graphe a
payé automatiquement **0,4 %** des demandes frauduleuses sur les mondes difficiles et n'a bloqué
aucune demande honnête ; 82 % des demandes honnêtes ont été payées immédiatement et 18 % ont attendu
dans la période de contestation. Les caractéristiques de graphe comptent surtout pour la part de
fraude que l'on peut bloquer sans intervention humaine : sur les mondes difficiles, elles la font
passer de 53 % à 69 %, ce qui réduit la file de revue manuelle.

![Courbes précision-rappel](docs/img/pr_curves.png)

### Exécution en direct sur une chaîne locale (`make demo`)

| Type de portefeuille (vérité du simulateur) | Demandes | Payées | Bloquées par le score | Contestées pendant la période |
|---|---|---|---|---|
| honnête | 343 | 343 | 0 | 0 |
| ferme de clics | 60 | 0 | 60 | 0 |
| ferme d'airdrop Sybil | 42 | 0 | 42 | 0 |
| Sybil furtif | 56 | 5 | 27 | 24 |
| bot | 14 | 3 | 0 | 11 |

Toutes les demandes honnêtes ont été payées et 164 des 172 demandes frauduleuses ont été arrêtées :
129 par le score seul et 35 par l'annonceur pendant la période de contestation de 6 heures (dans la
démo, le réviseur repère 80 % de la fraude qu'il examine et ne conteste jamais une demande honnête).

### Limites, en toute honnêteté

* Les données sont synthétiques et le simulateur comme le modèle ont le même auteur : les valeurs
  absolues sont donc optimistes. Ce qui compte, c'est la comparaison entre modèles et le jeu
  difficile.
* Les Sybils furtifs financés via des exchanges restent le point faible : leur graphe de financement
  ressemble à celui d'utilisateurs ordinaires, donc le modèle s'appuie sur la jeunesse des
  portefeuilles, leur faible activité et la réutilisation de scripts.
* L'oracle est un signataire unique de confiance. Un système en production utiliserait plusieurs
  signataires ou un réseau d'oracles décentralisé, des cautions pour les contestations et un
  indexeur de type subgraph.

## Démarrage rapide (en local, sans clé)

Prérequis : Node 20+, Python 3.11+.

```bash
make install
make test                 # 23 tests Solidity + tests Python

make node                 # terminal 1 : chaîne Hardhat locale
make deploy-local         # terminal 2 : déploiement des deux contrats
make demo                 # terminal 2 : rejoue une campagne de 3 jours (3 à 4 minutes environ)
make dashboard            # terminal 3 : ouvrir http://127.0.0.1:8000
```

`python -m adguard.export_static` (dans `offchain/`) intègre le tableau de bord et les données
d'une exécution terminée dans un seul fichier HTML, `docs/dashboard_preview.html`, qui s'ouvre sans
chaîne ni serveur.

`make train` régénère les mondes synthétiques, réentraîne le modèle et réécrit le rapport (environ
4 minutes sur 4 cœurs). Un modèle déjà entraîné est versionné dans `offchain/models/`.

Le compilateur est le paquet npm `solc` épinglé (0.8.24, EVM Cancun) : la compilation ne télécharge
donc rien.

## Déploiement sur Sepolia

Réseau de test uniquement. Utilisez un portefeuille neuf alimenté par un faucet Sepolia, jamais un
portefeuille qui contient de vrais fonds.

**Option A, GitHub Actions.** Ajoutez ces secrets au dépôt : `SEPOLIA_RPC_URL`,
`DEPLOYER_PRIVATE_KEY`, `ORACLE_ADDRESS`, `REPORTER_ADDRESS` (et en option `ETHERSCAN_API_KEY`).
Lancez ensuite le workflow **deploy-sepolia** depuis l'onglet Actions. Il exécute les tests,
déploie, vérifie les contrats et publie `deployments/sepolia.json` en artefact.

**Option B, en local.** Copiez `.env.example` vers `.env`, remplissez-le, puis :

```bash
cd contracts && npm run deploy:sepolia
cd ../offchain && python -m adguard.oracle --network sepolia
python -m adguard.dashboard --network sepolia
```

Le script de déploiement refuse toute chaîne autre que Sepolia (11155111) ou un nœud local.

## Structure du projet

```
contracts/            projet Hardhat
  src/                AdEventRegistry.sol, FraudAwareEscrow.sol
  test/               23 tests
  scripts/deploy.js   déploiement local + Sepolia, écrit deployments/<réseau>.json
offchain/
  adguard/            simulateur, caractéristiques, modèle, scoring, indexeur, oracle, démo, tableau de bord
  models/             modèle entraîné + métadonnées (seuils, métriques, version du modèle)
  tests/              absence de fuite du futur, signature identique à ethers, cohérence du scoring
docs/                 rapport du modèle et figures
.github/workflows/    CI et déploiement manuel sur Sepolia
```

## Pistes d'évolution

* Réseau de neurones sur graphe (GraphSAGE / GNN hétérogène) sur le graphe portefeuille–éditeur–financeur, comparé au GBM.
* Plusieurs signataires d'oracle (k parmi n) ou un réseau d'oracles décentralisé pour le score.
* Contestations avec caution et recours du demandeur pendant la période de contestation.
* Un subgraph pour l'indexation et le suivi de dérive sur du trafic Sepolia réel.

## Auteur

Haitam El-Harraq, élève ingénieur en dernière année, Big Data & Intelligence Artificielle, ENSA Tétouan.
