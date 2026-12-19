# Web3 Ad Fraud Detection with Graph Analytics and a Fraud-Aware Smart Contract Escrow

> **Conception et développement d'un système de détection de la fraude publicitaire décentralisée couplant l'analyse de graphes Web3 et un séquestre intelligent (Smart Contract Escrow) sur Ethereum Sepolia**

Decentralized ad networks, on-chain affiliate programs and Web3 quest/airdrop campaigns lose
budget to click farms, impression and conversion bots, and Sybil wallet clusters. This project is
a complete prototype that makes the payout itself fraud-aware:

1. **On-chain event layer.** Solidity contracts log impressions, clicks, conversions and reward claims.
2. **Off-chain graph analytics.** A Python pipeline rebuilds the interaction graph (wallets,
   publishers, campaigns, funders, timestamps) from chain data, extracts structural and temporal
   features and scores each claim with a calibrated gradient-boosting model.
3. **Fraud-aware escrow.** The score reaches the escrow as an EIP-712 signature from a risk
   oracle. Below the campaign's approve threshold the reward is paid at once, above the block
   threshold it is refused and the budget is released, and in between the claim waits in a
   **challenge window** where the advertiser can dispute it.

Everything runs end to end on a local chain with one command, and the contracts deploy to
**Ethereum Sepolia** (testnet only).

## Architecture

```mermaid
flowchart LR
    subgraph Users
        W[Wallets<br/>honest users, bots, Sybils]
        P[Publishers<br/>sites, dApps, quest pages]
        A[Advertiser]
    end
    subgraph Ethereum["Ethereum (Sepolia / local)"]
        R[AdEventRegistry<br/>impressions · clicks · conversions]
        E[FraudAwareEscrow<br/>budgets · claims · challenge window]
    end
    subgraph Offchain["Off-chain risk engine (Python)"]
        I[Indexer<br/>AdEvent + ClaimSubmitted logs<br/>ETH funding transfers]
        G[Interaction graph<br/>wallet · publisher · campaign · funder]
        F[34 features<br/>behaviour · funding · graph]
        M[Calibrated GBM<br/>risk score 0–10 000 bps]
        O[Risk oracle<br/>EIP-712 signer + keeper]
    end
    D[Dashboard<br/>FastAPI + Cytoscape]

    P -- SDK / reporter batches --> R
    W -- recordConversion --> R
    A -- createCampaign + budget --> E
    W -- submitClaim --> E
    R -- logs --> I
    E -- logs --> I
    I --> G --> F --> M --> O
    O -- settleClaim(score, signature) --> E
    O -- finalizeClaim after window --> E
    A -- disputeClaim in window --> E
    I --> D
    O --> D
```

### Escrow state machine

```mermaid
stateDiagram-v2
    [*] --> Pending: submitClaim (needs an on-chain conversion, one per wallet per campaign, reward reserved)
    Pending --> Approved: score < approveBelow → paid
    Pending --> Rejected: score ≥ blockAtOrAbove → reserve back to budget
    Pending --> Challenged: in between → window opens
    Challenged --> Rejected: advertiser disputes inside the window
    Challenged --> Approved: arbiter approves, or anyone finalizes after the window
    Challenged --> Rejected: arbiter rejects
```

## Smart contracts (`contracts/`)

| Contract | Role |
|---|---|
| `AdEventRegistry.sol` | Publishers register themselves. Trusted reporters (ad servers or publisher SDK relayers) batch up to 500 `AdEvent`s per transaction; wallets can record their own conversion. Timestamps more than 7 days old or more than 5 minutes ahead are refused. Only conversion counts are stored, because the escrow needs them; everything else lives in event logs for the indexer. |
| `FraudAwareEscrow.sol` | Holds advertiser budgets. Each campaign sets its reward, `approveBelow`, `blockAtOrAbove` (basis points) and challenge window. Claims need a recorded conversion and reserve the reward. `settleClaim` accepts an EIP-712 `RiskAssessment(claimId, riskScore, modelVersion, deadline)` signed by the risk oracle, relayed by anyone. Signatures are bound to the chain and the contract, expire, and cannot be replayed. Reentrancy guarded, custom errors, OpenZeppelin 5. |

23 Hardhat tests cover access control, timestamp bounds, batch limits, budget accounting, all
three settlement paths and both threshold edges, disputes inside and after the window, early
arbitration, forged / tampered / expired / cross-chain / cross-contract / replayed signatures,
oracle key rotation, and that the on-chain digest equals the one computed off-chain.

## Off-chain risk engine (`offchain/adguard/`)

| Module | What it does |
|---|---|
| `simulate.py` | Synthetic Web3 ad ecosystem with injected fraud: **click farms** (colluding publisher, shifts, high CTR, wallets funded together), **bots** (fixed timers, conversions seconds after the click), **Sybil airdrop farms** (peeling-chain funding, the same quest script run wallet after wallet), and **stealth Sybils** (funded through exchanges, human-like delays, decoy browsing). Honest confounders keep the task honest: exchange hot wallets that fund thousands of users, family multi-wallets, influencer bursts of new wallets, power users and real airdrop hunters. 1% of training labels are deliberately wrong. |
| `features.py` | 34 features computed **as of the claim time** (no look-ahead): behaviour (CTR, CVR, inter-event regularity, click-to-conversion delay, burstiness, hour entropy), funding graph (funder degree, hub flag, siblings funded in the same 3 h, amount uniformity, funding depth, wallet age), and graph context (funding-cluster size, cluster co-claims, timing synchrony with other wallets, duplicated action scripts, publisher concentration and CTR). |
| `model.py` | Trains on 8 worlds, calibrates (isotonic) and picks escrow thresholds on 3 validation worlds, reports on 3 test worlds and 2 hard worlds never seen in training. Compares a rules baseline, logistic regression and gradient boosting with and without graph features. |
| `chain.py` | Indexer for `AdEvent` / `ClaimSubmitted` logs and ETH funding transfers (block scan locally, Etherscan API on Sepolia) and the EIP-712 signer. |
| `oracle.py` | Real-time service: scores new claims, signs and relays `settleClaim`, finalizes expired challenge windows, writes an audit log with plain-language reasons. |
| `demo.py` | Plays a simulated 3-day campaign on a local chain with fast-forwarded time: 1,100 wallets, 900+ funding transfers, ~42,000 ad events, ~500 claims scored live. |
| `dashboard.py` | Campaign budgets, claims with risk and reasons, escrow decisions, and an interactive funding/interaction graph. |

## Results

Offline evaluation on worlds the model never saw (full report: [`docs/model_report.md`](docs/model_report.md)).

| Model | Test PR-AUC | Hard PR-AUC | Hard recall @ 1% FPR | Hard fraud blocked outright |
|---|---|---|---|---|
| Rules (CTR, speed, volume) | 0.583 | 0.458 | 0.04 | – |
| Logistic regression, behaviour only | 0.973 | 0.916 | 0.59 | 35.8% |
| Gradient boosting, behaviour only | 0.992 | 0.985 | 0.88 | 52.9% |
| **Gradient boosting, behaviour + funding + graph** | **0.997** | **0.990** | **0.91** | **69.5%** |

With the thresholds chosen on validation (approve < 5.7%, block ≥ 97.3%), the graph model on the
hard worlds paid **0.4%** of fraudulent claims automatically and blocked no honest claim; 82% of
honest claims were paid at once and 18% waited in the challenge window. The graph features matter
most for *how much* fraud can be blocked without a human: on hard worlds they raise the share of
fraud blocked outright from 53% to 69%, which shrinks the review queue.

![PR curves](docs/img/pr_curves.png)

### Live run on a local chain (`make demo`)

| Wallet type (simulation truth) | Claims | Paid | Blocked by score | Disputed in window |
|---|---|---|---|---|
| honest | 343 | 343 | 0 | 0 |
| click farm | 60 | 0 | 60 | 0 |
| Sybil airdrop farm | 42 | 0 | 42 | 0 |
| stealth Sybil | 56 | 5 | 28 | 23 |
| bot | 14 | 3 | 0 | 11 |

Every honest claim was paid and 164 of 172 fraudulent claims were stopped, 130 by the score alone
and 34 by the advertiser during the 6-hour challenge window (the demo's reviewer catches 80% of
the fraud it looks at and never disputes an honest claim).

### Honest caveats

* The data is synthetic and the simulator and model share an author, so absolute numbers are
  optimistic. The comparison between models, and the hard set, are the meaningful part.
* Stealth Sybils funded through exchanges are the weak spot: their funding graph looks like
  ordinary users, so the model leans on youth, thin activity and script reuse.
* The oracle is a single trusted signer. A production system would use several signers or a
  decentralized oracle network, bonds for disputes, and an indexer such as a subgraph.

## Quick start (local, no keys needed)

Requirements: Node 20+, Python 3.11+.

```bash
make install
make test                 # 23 Solidity tests + Python tests

make node                 # terminal 1: local Hardhat chain
make deploy-local         # terminal 2: deploy both contracts
make demo                 # terminal 2: replay a 3-day campaign (about 3-4 minutes)
make dashboard            # terminal 3: open http://127.0.0.1:8000
```

`python -m adguard.export_static` (in `offchain/`) bakes the dashboard and a finished run's data
into one HTML file, `docs/dashboard_preview.html`, that opens without a chain or a server.

`make train` regenerates the synthetic worlds, retrains the model and rewrites the report
(about 4 minutes on 4 cores). A trained model is committed in `offchain/models/`.

The compiler is the pinned `solc` npm package (0.8.24, Cancun EVM), so compiling does not
download anything.

## Deploying to Sepolia

Testnet only. Use a fresh wallet funded from a Sepolia faucet, never one that holds real funds.

**Option A, GitHub Actions.** Add these repository secrets: `SEPOLIA_RPC_URL`,
`DEPLOYER_PRIVATE_KEY`, `ORACLE_ADDRESS`, `REPORTER_ADDRESS` (and optionally
`ETHERSCAN_API_KEY`). Then run the **deploy-sepolia** workflow from the Actions tab. It runs
the tests, deploys, verifies the contracts and uploads `deployments/sepolia.json`.

**Option B, locally.** Copy `.env.example` to `.env`, fill it in, then:

```bash
cd contracts && npm run deploy:sepolia
cd ../offchain && python -m adguard.oracle --network sepolia
python -m adguard.dashboard --network sepolia
```

The deploy script refuses any chain other than Sepolia (11155111) or a local node.

## Project structure

```
contracts/            Hardhat project
  src/                AdEventRegistry.sol, FraudAwareEscrow.sol
  test/               23 tests
  scripts/deploy.js   local + Sepolia deployment, writes deployments/<network>.json
offchain/
  adguard/            simulator, features, model, scorer, indexer, oracle, demo, dashboard
  models/             trained model + metadata (thresholds, metrics, model version)
  tests/              no-look-ahead check, signature parity with ethers, scoring sanity
docs/                 model report and figures
.github/workflows/    CI and the manual Sepolia deployment
```

## Roadmap

* Graph neural network (GraphSAGE / heterogeneous GNN) on the wallet–publisher–funder graph, compared with the GBM.
* Several oracle signers (k-of-n) or a decentralized oracle network for the score.
* Bonded disputes and claimant appeals during the challenge window.
* A subgraph for indexing and drift monitoring on live Sepolia traffic.

## Author

Haitam El-Harraq, final-year engineering student, Big Data & AI, ENSA Tétouan.
