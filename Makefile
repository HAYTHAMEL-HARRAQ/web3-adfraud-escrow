.PHONY: install test test-contracts test-python node deploy-local demo dashboard oracle train

install:
	cd contracts && npm ci
	pip install -r offchain/requirements.txt

test: test-contracts test-python

test-contracts:
	cd contracts && npx hardhat test

test-python:
	cd offchain && python -m pytest -q tests

node:            ## terminal 1
	cd contracts && npx hardhat node

deploy-local:    ## terminal 2
	cd contracts && npx hardhat run scripts/deploy.js --network localhost

demo:            ## replays a simulated 3-day campaign on the local chain
	cd offchain && python -m adguard.demo

dashboard:       ## http://127.0.0.1:8000
	cd offchain && python -m adguard.dashboard

oracle:          ## standalone oracle loop (local chain)
	cd offchain && python -m adguard.oracle --network localhost

train:           ## regenerate synthetic worlds, retrain, rewrite docs/model_report.md
	cd offchain && python -m adguard.model
