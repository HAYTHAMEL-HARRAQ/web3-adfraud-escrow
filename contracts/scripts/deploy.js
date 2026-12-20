// Deploys AdEventRegistry + FraudAwareEscrow and writes ../deployments/<network>.json.
//
// Local:    npx hardhat run scripts/deploy.js --network localhost
//           (owner = account 0, oracle signer = account 1, reporter = account 2)
// Sepolia:  set SEPOLIA_RPC_URL, DEPLOYER_PRIVATE_KEY, ORACLE_ADDRESS and REPORTER_ADDRESS
//           in ../.env (never commit it), then --network sepolia
const fs = require("fs");
const path = require("path");
const { ethers, network, artifacts } = require("hardhat");

async function main() {
  const signers = await ethers.getSigners();
  const deployer = signers[0];
  const isLocal = network.name === "localhost" || network.name === "hardhat";
  const oracle = process.env.ORACLE_ADDRESS || (isLocal ? signers[1].address : undefined);
  const reporter = process.env.REPORTER_ADDRESS || (isLocal ? signers[2].address : undefined);
  if (!oracle || !reporter) throw new Error("Définissez ORACLE_ADDRESS et REPORTER_ADDRESS pour les réseaux non locaux");
  const chainId = Number((await ethers.provider.getNetwork()).chainId);
  if (!isLocal && chainId !== 11155111) throw new Error(`Déploiement refusé sur la chaîne ${chainId} : uniquement Sepolia (11155111) ou un nœud local`);

  const startBlock = await ethers.provider.getBlockNumber();
  console.log(`network=${network.name} deployer=${deployer.address}`);
  const registry = await ethers.deployContract("AdEventRegistry", [deployer.address]);
  await registry.waitForDeployment();
  const escrow = await ethers.deployContract("FraudAwareEscrow", [deployer.address, await registry.getAddress(), oracle]);
  await escrow.waitForDeployment();
  await (await registry.setReporter(reporter, true)).wait();

  const out = {
    network: network.name,
    chainId,
    startBlock,
    deployer: deployer.address,
    oracle,
    reporter,
    registry: { address: await registry.getAddress(), abi: (await artifacts.readArtifact("AdEventRegistry")).abi },
    escrow: { address: await escrow.getAddress(), abi: (await artifacts.readArtifact("FraudAwareEscrow")).abi },
  };
  const dir = path.join(__dirname, "..", "..", "deployments");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${network.name}.json`), JSON.stringify(out, null, 2));
  console.log(`registry=${out.registry.address}\nescrow=${out.escrow.address}\nécrit : deployments/${network.name}.json`);
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
