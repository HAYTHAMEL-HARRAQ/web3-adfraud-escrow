"""Web3 plumbing: contract handles, an on-chain indexer and the oracle's EIP-712 signer."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from eth_account import Account
from eth_account.messages import encode_typed_data
from web3 import Web3

ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENTS = ROOT / "deployments"

STATUS = {0: "none", 1: "pending", 2: "challenged", 3: "approved", 4: "rejected"}


def connect(rpc_url: str | None = None) -> Web3:
    url = rpc_url or os.environ.get("RPC_URL", "http://127.0.0.1:8545")
    w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 60}))
    if not w3.is_connected():
        raise ConnectionError(f"impossible de joindre un nœud Ethereum à {url}")
    return w3


@dataclass
class Deployment:
    network: str
    chain_id: int
    registry: str
    escrow: str
    start_block: int
    registry_abi: list
    escrow_abi: list

    @classmethod
    def load(cls, network: str = "localhost") -> "Deployment":
        data = json.loads((DEPLOYMENTS / f"{network}.json").read_text())
        return cls(network=network, chain_id=data["chainId"], registry=data["registry"]["address"],
                   escrow=data["escrow"]["address"], start_block=data["startBlock"],
                   registry_abi=data["registry"]["abi"], escrow_abi=data["escrow"]["abi"])

    def contracts(self, w3: Web3):
        return (w3.eth.contract(address=self.registry, abi=self.registry_abi),
                w3.eth.contract(address=self.escrow, abi=self.escrow_abi))


# ---------------------------------------------------------------- signing
def model_version_bytes32(version: str) -> bytes:
    raw = version.encode()[:32]
    return raw + b"\x00" * (32 - len(raw))


def sign_risk(private_key: str, escrow: str, chain_id: int, claim_id: int, score_bps: int,
              model_version: bytes, deadline: int) -> bytes:
    typed = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "RiskAssessment": [
                {"name": "claimId", "type": "uint256"},
                {"name": "riskScore", "type": "uint16"},
                {"name": "modelVersion", "type": "bytes32"},
                {"name": "deadline", "type": "uint64"},
            ],
        },
        "primaryType": "RiskAssessment",
        "domain": {"name": "FraudAwareEscrow", "version": "1", "chainId": chain_id,
                   "verifyingContract": Web3.to_checksum_address(escrow)},
        "message": {"claimId": claim_id, "riskScore": score_bps, "modelVersion": model_version,
                    "deadline": deadline},
    }
    signed = Account.sign_message(encode_typed_data(full_message=typed), private_key)
    return bytes(signed.signature)


# ---------------------------------------------------------------- indexer
class Indexer:
    """Rebuilds the interaction graph tables from contract logs and native transfers.

    Funding edges come from plain ETH transfers. On a local chain every block is scanned.
    On Sepolia, scanning every block is not practical, so pass ``funding_lookup``: a callable
    that returns the first funding transfer of a wallet (see :func:`etherscan_funding`).
    """

    def __init__(self, w3: Web3, dep: Deployment, chunk: int = 2_000, funding_lookup=None):
        self.w3, self.dep, self.chunk = w3, dep, chunk
        self.registry, self.escrow = dep.contracts(w3)
        self.funding_lookup = funding_lookup
        self.next_block = dep.start_block
        self._events: list[tuple] = []
        self._claims: list[tuple] = []
        self._funding: dict[str, tuple] = {}
        self._block_ts: dict[int, int] = {}
        self._scan_from = 0  # native transfers are scanned from genesis on local chains

    def _ts(self, block: int) -> int:
        if block not in self._block_ts:
            self._block_ts[block] = self.w3.eth.get_block(block)["timestamp"]
        return self._block_ts[block]

    def sync(self) -> int:
        head = self.w3.eth.block_number
        start = self.next_block
        while start <= head:
            end = min(start + self.chunk - 1, head)
            for log in self.registry.events.AdEvent().get_logs(from_block=start, to_block=end):
                a = log["args"]
                self._events.append((int(a["timestamp"]), a["wallet"].lower(), a["publisher"].lower(),
                                     int(a["campaignId"]), int(a["kind"])))
            for log in self.escrow.events.ClaimSubmitted().get_logs(from_block=start, to_block=end):
                a = log["args"]
                self._claims.append((int(a["claimId"]), a["claimant"].lower(), int(a["campaignId"]),
                                     a["publisher"].lower(), self._ts(log["blockNumber"]), int(a["amount"])))
            start = end + 1
        if self.funding_lookup is None:
            self._scan_transfers(head)
        else:
            for _, w, *_ in self._claims:
                if w not in self._funding:
                    found = self.funding_lookup(w)
                    if found:
                        self._funding[w] = found
        self.next_block = head + 1
        return head

    def _scan_transfers(self, head: int) -> None:
        for b in range(self._scan_from, head + 1):
            blk = self.w3.eth.get_block(b, full_transactions=True)
            for tx in blk["transactions"]:
                if tx["value"] > 0 and tx["to"] is not None and len(tx["input"]) == 0:
                    to = tx["to"].lower()
                    if to not in self._funding:
                        self._funding[to] = (tx["from"].lower(), int(blk["timestamp"]),
                                             float(Web3.from_wei(tx["value"], "ether")))
        self._scan_from = head + 1

    @property
    def events(self) -> pd.DataFrame:
        return pd.DataFrame(self._events, columns=["ts", "wallet", "publisher", "campaign", "kind"])

    @property
    def claims(self) -> pd.DataFrame:
        return pd.DataFrame(self._claims, columns=["claim_id", "wallet", "campaign", "publisher", "ts", "amount_wei"])

    @property
    def funding(self) -> pd.DataFrame:
        rows = [(f, w, ts, amt) for w, (f, ts, amt) in self._funding.items()]
        return pd.DataFrame(rows, columns=["funder", "wallet", "ts", "amount"])


def etherscan_funding(api_key: str | None = None, chain_id: int = 11155111):
    """First incoming ETH transfer of a wallet, via the Etherscan v2 API (Sepolia by default)."""
    import requests

    key = api_key or os.environ["ETHERSCAN_API_KEY"]

    def lookup(wallet: str):
        r = requests.get("https://api.etherscan.io/v2/api", timeout=30, params={
            "chainid": chain_id, "module": "account", "action": "txlist", "address": wallet,
            "startblock": 0, "endblock": 99999999, "page": 1, "offset": 50, "sort": "asc", "apikey": key})
        for tx in r.json().get("result", []) or []:
            if isinstance(tx, dict) and tx.get("to", "").lower() == wallet and int(tx.get("value", 0)) > 0:
                return tx["from"].lower(), int(tx["timeStamp"]), int(tx["value"]) / 1e18
        return None

    return lookup
