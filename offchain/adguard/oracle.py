"""Risk oracle: watches the escrow, scores new claims and settles them on-chain.

For every ``ClaimSubmitted`` event it rebuilds the interaction graph from chain data,
computes the claim's features as of the claim's block time, signs an EIP-712
``RiskAssessment`` with the oracle key and relays ``settleClaim``. As a keeper it also
finalizes challenged claims whose window has passed without a dispute.

    python -m adguard.oracle --network localhost          # local chain, Hardhat dev keys
    python -m adguard.oracle --network sepolia            # keys from .env

Keys are read from the environment (ORACLE_PRIVATE_KEY, RELAYER_PRIVATE_KEY). They are
never logged or written to the state file.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from eth_account import Account

from .chain import ROOT, STATUS, Deployment, Indexer, connect, etherscan_funding, model_version_bytes32, sign_risk
from .features import FeatureBuilder
from .scoring import RiskScorer

STATE = ROOT / "state" / "oracle_state.json"

# Hardhat's public development accounts, derived from Hardhat's published test mnemonic.
# They hold no real value and are only used on the local chain; any other network must
# provide its own keys through the environment.
HARDHAT_MNEMONIC = "test test test test test test test test test test test junk"


def _hardhat_key(index: int) -> str:
    Account.enable_unaudited_hdwallet_features()
    acct = Account.from_mnemonic(HARDHAT_MNEMONIC, account_path=f"m/44'/60'/0'/0/{index}")
    return acct.key.hex() if acct.key.hex().startswith("0x") else "0x" + acct.key.hex()


HARDHAT_KEYS = {role: _hardhat_key(i) for i, role in enumerate(["owner", "oracle", "reporter", "advertiser"])}


class TxSender:
    def __init__(self, w3, key: str):
        self.w3, self.acct = w3, Account.from_key(key)
        self.nonce = w3.eth.get_transaction_count(self.acct.address)

    @property
    def address(self) -> str:
        return self.acct.address

    def send(self, fn=None, to: str | None = None, value: int = 0, gas: int | None = None, wait: bool = False):
        tx = {"from": self.acct.address, "nonce": self.nonce, "value": value, "chainId": self.w3.eth.chain_id,
              "maxFeePerGas": self.w3.to_wei(30, "gwei"), "maxPriorityFeePerGas": self.w3.to_wei(1, "gwei")}
        if fn is not None:
            tx = fn.build_transaction({**tx, "gas": gas or 3_000_000})
            if gas is None:
                tx["gas"] = int(self.w3.eth.estimate_gas({k: v for k, v in tx.items() if k != "gas"}) * 1.2)
        else:
            tx.update({"to": to, "gas": 21_000})
        signed = self.acct.sign_transaction(tx)
        h = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        self.nonce += 1
        if wait:
            r = self.w3.eth.wait_for_transaction_receipt(h)
            if r.status != 1:
                raise RuntimeError(f"transaction {h.hex()} reverted")
        return h


class Oracle:
    def __init__(self, w3, dep: Deployment, scorer: RiskScorer, signer_key: str, relayer_key: str,
                 state_path: Path = STATE, funding_lookup=None, deadline_s: int = 3600, verbose: bool = True):
        self.w3, self.dep, self.scorer = w3, dep, scorer
        self.registry, self.escrow = dep.contracts(w3)
        self._signer_key = signer_key
        self.relayer = TxSender(w3, relayer_key)
        self.indexer = Indexer(w3, dep, funding_lookup=funding_lookup)
        self.state_path = state_path
        self.deadline_s = deadline_s
        self.verbose = verbose
        self.version_b32 = model_version_bytes32(scorer.version)
        self.state = {"model_version": scorer.version, "claims": {}}
        if state_path.exists():
            old = json.loads(state_path.read_text())
            if old.get("escrow") == dep.escrow:
                self.state = old
        self.state["escrow"] = dep.escrow
        signer = Account.from_key(signer_key).address
        on_chain = self.escrow.functions.riskOracle().call()
        if signer.lower() != on_chain.lower():
            raise ValueError(f"la clé de l'oracle {signer} ne correspond pas au riskOracle du séquestre {on_chain}")

    def log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _campaign(self, cid: int) -> dict:
        c = self.escrow.functions.campaigns(cid).call()
        return {"approve_below": c[4], "block_at_or_above": c[5], "challenge_window": c[6]}

    def tick(self) -> dict:
        self.indexer.sync()
        claims = self.indexer.claims
        done = {"scored": 0, "finalized": 0}
        if claims.empty:
            return done
        pending = []
        for r in claims.itertuples(index=False):
            status = self.escrow.functions.claims(r.claim_id).call()[4]
            entry = self.state["claims"].setdefault(str(r.claim_id), {
                "claim_id": r.claim_id, "wallet": r.wallet, "campaign": r.campaign,
                "publisher": r.publisher, "submitted_at": r.ts})
            entry["status"] = STATUS[status]
            if status == 1:
                pending.append(r)
            elif status == 2:
                ends = self.escrow.functions.claims(r.claim_id).call()[7]
                entry["challenge_ends_at"] = ends
                now = self.w3.eth.get_block("latest")["timestamp"]
                if now >= ends:
                    self.relayer.send(self.escrow.functions.finalizeClaim(r.claim_id), wait=True)
                    entry["status"] = "approved"
                    entry["finalized"] = True
                    done["finalized"] += 1
        if pending:
            fb = FeatureBuilder(self.indexer.events, self.indexer.funding, claims)
            now = self.w3.eth.get_block("latest")["timestamp"]
            for r in pending:
                res = self.scorer.score_claim(fb, r.wallet, int(r.campaign), r.publisher, float(r.ts))
                bps, deadline = res["risk_bps"], int(now + self.deadline_s)
                sig = sign_risk(self._signer_key, self.dep.escrow, self.dep.chain_id, int(r.claim_id), bps,
                                self.version_b32, deadline)
                h = self.relayer.send(self.escrow.functions.settleClaim(int(r.claim_id), bps, self.version_b32,
                                                                        deadline, sig), wait=True)
                c = self._campaign(int(r.campaign))
                decision = self.scorer.decision(bps, c["approve_below"], c["block_at_or_above"])
                entry = self.state["claims"][str(r.claim_id)]
                entry.update({
                    "risk_bps": bps, "decision": decision, "reasons": res["reasons"],
                    "features": {k: (None if v != v else round(float(v), 4)) for k, v in res["features"].items()},
                    "settle_tx": "0x" + h.hex().removeprefix("0x"), "scored_at": now,
                    "status": STATUS[self.escrow.functions.claims(int(r.claim_id)).call()[4]],
                })
                done["scored"] += 1
                self.log(f"demande {r.claim_id} : risque {bps / 100:.1f} % -> {decision}"
                         + (f" ({'; '.join(res['reasons'][:2])})" if res["reasons"] else ""))
        self.save()
        return done

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_at"] = int(time.time())
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, default=str))
        tmp.replace(self.state_path)


def keys_for(network: str) -> tuple[str, str]:
    load_dotenv(ROOT / ".env")
    if network == "localhost":
        return (os.environ.get("ORACLE_PRIVATE_KEY", HARDHAT_KEYS["oracle"]),
                os.environ.get("RELAYER_PRIVATE_KEY", HARDHAT_KEYS["oracle"]))
    signer = os.environ.get("ORACLE_PRIVATE_KEY")
    if not signer:
        raise SystemExit("ORACLE_PRIVATE_KEY n'est pas défini (ajoutez-le à .env ou aux secrets de la CI)")
    return signer, os.environ.get("RELAYER_PRIVATE_KEY", signer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="localhost")
    ap.add_argument("--rpc", default=None)
    ap.add_argument("--interval", type=float, default=12.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    rpc = a.rpc or (os.environ.get("SEPOLIA_RPC_URL") if a.network == "sepolia" else None)
    w3 = connect(rpc)
    dep = Deployment.load(a.network)
    signer, relayer = keys_for(a.network)
    lookup = etherscan_funding() if a.network == "sepolia" and os.environ.get("ETHERSCAN_API_KEY") else None
    oracle = Oracle(w3, dep, RiskScorer(), signer, relayer, funding_lookup=lookup)
    print(f"oracle actif sur {a.network}, modèle {oracle.scorer.version}")
    while True:
        oracle.tick()
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
