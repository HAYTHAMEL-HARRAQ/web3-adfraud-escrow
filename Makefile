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

demo:            ## rejoue une campagne simulée de 3 jours sur la chaîne locale
	cd offchain && python -m adguard.demo

dashboard:       ## http://127.0.0.1:8000
	cd offchain && python -m adguard.dashboard

oracle:          ## boucle autonome de l'oracle (chaîne locale)
	cd offchain && python -m adguard.oracle --network localhost

train:           ## régénère les mondes synthétiques, réentraîne, réécrit docs/model_report.md
	cd offchain && python -m adguard.model
