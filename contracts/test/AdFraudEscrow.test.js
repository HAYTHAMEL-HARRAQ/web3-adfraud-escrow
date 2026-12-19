const { expect } = require("chai");
const { ethers } = require("hardhat");
const { loadFixture, time } = require("@nomicfoundation/hardhat-toolbox/network-helpers");
const { anyValue } = require("@nomicfoundation/hardhat-chai-matchers/withArgs");

const Kind = { Impression: 0, Click: 1, Conversion: 2 };
const Status = { None: 0, Pending: 1, Challenged: 2, Approved: 3, Rejected: 4 };
const MODEL = ethers.encodeBytes32String("gbm-v1");
const REWARD = ethers.parseEther("0.01");
const WINDOW = 24 * 3600;

async function signRisk(signer, escrow, claimId, score, deadline, model = MODEL, overrideDomain = {}) {
  const { chainId } = await ethers.provider.getNetwork();
  const domain = {
    name: "FraudAwareEscrow",
    version: "1",
    chainId,
    verifyingContract: await escrow.getAddress(),
    ...overrideDomain,
  };
  const types = {
    RiskAssessment: [
      { name: "claimId", type: "uint256" },
      { name: "riskScore", type: "uint16" },
      { name: "modelVersion", type: "bytes32" },
      { name: "deadline", type: "uint64" },
    ],
  };
  return signer.signTypedData(domain, types, { claimId, riskScore: score, modelVersion: model, deadline });
}

async function deploy() {
  const [owner, oracle, reporter, advertiser, publisher, alice, bob, carol, mallory] = await ethers.getSigners();
  const registry = await ethers.deployContract("AdEventRegistry", [owner.address]);
  const escrow = await ethers.deployContract("FraudAwareEscrow", [
    owner.address,
    await registry.getAddress(),
    oracle.address,
  ]);
  await registry.setReporter(reporter.address, true);
  await registry.connect(publisher).registerPublisher("ipfs://publisher-meta");
  // approve < 30%, block >= 70%, 1 day challenge window
  await escrow.connect(advertiser).createCampaign(REWARD, 3000, 7000, WINDOW, { value: ethers.parseEther("1") });
  return { owner, oracle, reporter, advertiser, publisher, alice, bob, carol, mallory, registry, escrow };
}

async function withConversion(ctx, wallet, campaignId = 1) {
  const now = await time.latest();
  return ctx.registry.connect(ctx.reporter).logEvents([
    { campaignId, publisher: ctx.publisher.address, wallet: wallet.address, kind: Kind.Impression, timestamp: now - 60 },
    { campaignId, publisher: ctx.publisher.address, wallet: wallet.address, kind: Kind.Click, timestamp: now - 50 },
    { campaignId, publisher: ctx.publisher.address, wallet: wallet.address, kind: Kind.Conversion, timestamp: now - 10 },
  ]);
}

async function claimFor(ctx, wallet) {
  await withConversion(ctx, wallet);
  await ctx.escrow.connect(wallet).submitClaim(1, ctx.publisher.address);
  return ctx.escrow.claimCount();
}

describe("AdEventRegistry", function () {
  it("only lets reporters log events", async function () {
    const ctx = await loadFixture(deploy);
    const now = await time.latest();
    const ev = { campaignId: 1, publisher: ctx.publisher.address, wallet: ctx.alice.address, kind: Kind.Click, timestamp: now };
    await expect(ctx.registry.connect(ctx.alice).logEvents([ev])).to.be.revertedWithCustomError(ctx.registry, "NotReporter");
  });

  it("emits one AdEvent per item and counts conversions", async function () {
    const ctx = await loadFixture(deploy);
    const tx = await withConversion(ctx, ctx.alice);
    const receipt = await tx.wait();
    expect(receipt.logs.length).to.equal(3);
    await expect(tx).to.emit(ctx.registry, "AdEvent").withArgs(1, ctx.publisher.address, ctx.alice.address, Kind.Conversion, anyValue, ctx.reporter.address);
    expect(await ctx.registry.conversions(1, ctx.alice.address)).to.equal(1);
    expect(await ctx.registry.eventCount(1, Kind.Impression)).to.equal(1);
    expect(await ctx.registry.eventCount(1, Kind.Click)).to.equal(1);
  });

  it("rejects unknown publishers", async function () {
    const ctx = await loadFixture(deploy);
    const now = await time.latest();
    const ev = { campaignId: 1, publisher: ctx.mallory.address, wallet: ctx.alice.address, kind: Kind.Click, timestamp: now };
    await expect(ctx.registry.connect(ctx.reporter).logEvents([ev]))
      .to.be.revertedWithCustomError(ctx.registry, "UnknownPublisher")
      .withArgs(ctx.mallory.address);
  });

  it("rejects timestamps that are too old or in the future", async function () {
    const ctx = await loadFixture(deploy);
    const now = await time.latest();
    const base = { campaignId: 1, publisher: ctx.publisher.address, wallet: ctx.alice.address, kind: Kind.Click };
    await expect(ctx.registry.connect(ctx.reporter).logEvents([{ ...base, timestamp: now - 8 * 24 * 3600 }]))
      .to.be.revertedWithCustomError(ctx.registry, "BadTimestamp");
    await expect(ctx.registry.connect(ctx.reporter).logEvents([{ ...base, timestamp: now + 3600 }]))
      .to.be.revertedWithCustomError(ctx.registry, "BadTimestamp");
  });

  it("caps batch size", async function () {
    const ctx = await loadFixture(deploy);
    const now = await time.latest();
    const ev = { campaignId: 1, publisher: ctx.publisher.address, wallet: ctx.alice.address, kind: Kind.Impression, timestamp: now };
    await expect(ctx.registry.connect(ctx.reporter).logEvents(Array(501).fill(ev)))
      .to.be.revertedWithCustomError(ctx.registry, "BatchTooLarge");
  });

  it("lets a wallet record its own conversion", async function () {
    const ctx = await loadFixture(deploy);
    await ctx.registry.connect(ctx.bob).recordConversion(1, ctx.publisher.address);
    expect(await ctx.registry.conversions(1, ctx.bob.address)).to.equal(1);
  });
});

describe("FraudAwareEscrow", function () {
  describe("campaigns", function () {
    it("validates thresholds and window", async function () {
      const { escrow, advertiser } = await loadFixture(deploy);
      await expect(escrow.connect(advertiser).createCampaign(REWARD, 8000, 7000, WINDOW)).to.be.revertedWithCustomError(escrow, "BadThresholds");
      await expect(escrow.connect(advertiser).createCampaign(REWARD, 1000, 10001, WINDOW)).to.be.revertedWithCustomError(escrow, "BadThresholds");
      await expect(escrow.connect(advertiser).createCampaign(REWARD, 1000, 7000, 31 * 24 * 3600)).to.be.revertedWithCustomError(escrow, "BadThresholds");
    });

    it("lets the advertiser withdraw only unreserved budget", async function () {
      const ctx = await loadFixture(deploy);
      await claimFor(ctx, ctx.alice); // reserves 0.01
      await expect(ctx.escrow.connect(ctx.advertiser).withdrawBudget(1, ethers.parseEther("1"))).to.be.revertedWithCustomError(ctx.escrow, "InsufficientBudget");
      await expect(ctx.escrow.connect(ctx.mallory).withdrawBudget(1, 1)).to.be.revertedWithCustomError(ctx.escrow, "NotAdvertiser");
      await expect(ctx.escrow.connect(ctx.advertiser).withdrawBudget(1, ethers.parseEther("0.99"))).to.changeEtherBalance(ctx.advertiser, ethers.parseEther("0.99"));
    });
  });

  describe("claims", function () {
    it("requires a recorded conversion", async function () {
      const ctx = await loadFixture(deploy);
      await expect(ctx.escrow.connect(ctx.alice).submitClaim(1, ctx.publisher.address)).to.be.revertedWithCustomError(ctx.escrow, "NoConversion");
    });

    it("allows one claim per wallet per campaign and reserves the reward", async function () {
      const ctx = await loadFixture(deploy);
      await withConversion(ctx, ctx.alice);
      await expect(ctx.escrow.connect(ctx.alice).submitClaim(1, ctx.publisher.address))
        .to.emit(ctx.escrow, "ClaimSubmitted")
        .withArgs(1, 1, ctx.alice.address, ctx.publisher.address, REWARD);
      await expect(ctx.escrow.connect(ctx.alice).submitClaim(1, ctx.publisher.address)).to.be.revertedWithCustomError(ctx.escrow, "AlreadyClaimed");
      const c = await ctx.escrow.campaigns(1);
      expect(c.reserved).to.equal(REWARD);
      expect(c.available).to.equal(ethers.parseEther("1") - REWARD);
    });

    it("rejects claims on paused or unfunded campaigns", async function () {
      const ctx = await loadFixture(deploy);
      await withConversion(ctx, ctx.alice);
      await ctx.escrow.connect(ctx.advertiser).setCampaignActive(1, false);
      await expect(ctx.escrow.connect(ctx.alice).submitClaim(1, ctx.publisher.address)).to.be.revertedWithCustomError(ctx.escrow, "CampaignInactive");
      await ctx.escrow.connect(ctx.advertiser).createCampaign(REWARD, 3000, 7000, WINDOW); // campaign 2, no budget
      await withConversion(ctx, ctx.bob, 2);
      await expect(ctx.escrow.connect(ctx.bob).submitClaim(2, ctx.publisher.address)).to.be.revertedWithCustomError(ctx.escrow, "InsufficientBudget");
    });
  });

  describe("settlement", function () {
    it("pays low-risk claims immediately", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      const sig = await signRisk(ctx.oracle, ctx.escrow, id, 1200, deadline);
      await expect(ctx.escrow.connect(ctx.carol).settleClaim(id, 1200, MODEL, deadline, sig)).to.changeEtherBalance(ctx.alice, REWARD);
      const cl = await ctx.escrow.claims(id);
      expect(cl.status).to.equal(Status.Approved);
      expect(cl.riskScore).to.equal(1200);
      expect((await ctx.escrow.campaigns(1)).reserved).to.equal(0);
    });

    it("blocks high-risk claims and returns the reserve to the budget", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      const sig = await signRisk(ctx.oracle, ctx.escrow, id, 9100, deadline);
      await expect(ctx.escrow.settleClaim(id, 9100, MODEL, deadline, sig)).to.emit(ctx.escrow, "ClaimRejected").withArgs(id);
      const c = await ctx.escrow.campaigns(1);
      expect(c.available).to.equal(ethers.parseEther("1"));
      expect(c.reserved).to.equal(0);
    });

    it("treats the block threshold as inclusive and the approve threshold as exclusive", async function () {
      const ctx = await loadFixture(deploy);
      const a = await claimFor(ctx, ctx.alice);
      const b = await claimFor(ctx, ctx.bob);
      const deadline = (await time.latest()) + 600;
      await ctx.escrow.settleClaim(a, 7000, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, a, 7000, deadline));
      await ctx.escrow.settleClaim(b, 3000, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, b, 3000, deadline));
      expect((await ctx.escrow.claims(a)).status).to.equal(Status.Rejected);
      expect((await ctx.escrow.claims(b)).status).to.equal(Status.Challenged);
    });

    it("puts mid-risk claims in a challenge window, then pays if undisputed", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      const sig = await signRisk(ctx.oracle, ctx.escrow, id, 5000, deadline);
      await expect(ctx.escrow.settleClaim(id, 5000, MODEL, deadline, sig)).to.emit(ctx.escrow, "ClaimChallenged");
      expect((await ctx.escrow.claims(id)).status).to.equal(Status.Challenged);
      await expect(ctx.escrow.finalizeClaim(id)).to.be.revertedWithCustomError(ctx.escrow, "WindowOpen");
      await time.increase(WINDOW);
      await expect(ctx.escrow.connect(ctx.carol).finalizeClaim(id)).to.changeEtherBalance(ctx.alice, REWARD);
    });

    it("lets the advertiser dispute inside the window only", async function () {
      const ctx = await loadFixture(deploy);
      const a = await claimFor(ctx, ctx.alice);
      const b = await claimFor(ctx, ctx.bob);
      const deadline = (await time.latest()) + 600;
      await ctx.escrow.settleClaim(a, 5000, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, a, 5000, deadline));
      await ctx.escrow.settleClaim(b, 5000, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, b, 5000, deadline));
      await expect(ctx.escrow.connect(ctx.mallory).disputeClaim(a)).to.be.revertedWithCustomError(ctx.escrow, "NotAdvertiser");
      await expect(ctx.escrow.connect(ctx.advertiser).disputeClaim(a)).to.emit(ctx.escrow, "ClaimDisputed");
      expect((await ctx.escrow.claims(a)).status).to.equal(Status.Rejected);
      await time.increase(WINDOW);
      await expect(ctx.escrow.connect(ctx.advertiser).disputeClaim(b)).to.be.revertedWithCustomError(ctx.escrow, "WindowClosed");
    });

    it("lets the arbiter resolve a challenge early", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      await ctx.escrow.settleClaim(id, 4000, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, id, 4000, deadline));
      await expect(ctx.escrow.connect(ctx.mallory).resolveChallenge(id, true)).to.be.revertedWithCustomError(ctx.escrow, "OwnableUnauthorizedAccount");
      await expect(ctx.escrow.resolveChallenge(id, true)).to.changeEtherBalance(ctx.alice, REWARD);
    });

    it("rejects signatures from anyone but the oracle", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      const forged = await signRisk(ctx.alice, ctx.escrow, id, 0, deadline);
      await expect(ctx.escrow.settleClaim(id, 0, MODEL, deadline, forged)).to.be.revertedWithCustomError(ctx.escrow, "BadSignature");
    });

    it("rejects a signature whose score or claim was tampered with", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      const sig = await signRisk(ctx.oracle, ctx.escrow, id, 9500, deadline);
      await expect(ctx.escrow.settleClaim(id, 100, MODEL, deadline, sig)).to.be.revertedWithCustomError(ctx.escrow, "BadSignature");
    });

    it("rejects signatures made for another contract or chain", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const deadline = (await time.latest()) + 600;
      const otherContract = await signRisk(ctx.oracle, ctx.escrow, id, 0, deadline, MODEL, { verifyingContract: ctx.registry.target });
      const otherChain = await signRisk(ctx.oracle, ctx.escrow, id, 0, deadline, MODEL, { chainId: 11155111 });
      await expect(ctx.escrow.settleClaim(id, 0, MODEL, deadline, otherContract)).to.be.revertedWithCustomError(ctx.escrow, "BadSignature");
      await expect(ctx.escrow.settleClaim(id, 0, MODEL, deadline, otherChain)).to.be.revertedWithCustomError(ctx.escrow, "BadSignature");
    });

    it("rejects expired assessments, replays and out-of-range scores", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      const past = (await time.latest()) - 1;
      await expect(ctx.escrow.settleClaim(id, 0, MODEL, past, await signRisk(ctx.oracle, ctx.escrow, id, 0, past))).to.be.revertedWithCustomError(ctx.escrow, "SignatureExpired");
      const deadline = (await time.latest()) + 600;
      await expect(ctx.escrow.settleClaim(id, 10001, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, id, 10001, deadline))).to.be.revertedWithCustomError(ctx.escrow, "BadScore");
      const sig = await signRisk(ctx.oracle, ctx.escrow, id, 100, deadline);
      await ctx.escrow.settleClaim(id, 100, MODEL, deadline, sig);
      await expect(ctx.escrow.settleClaim(id, 100, MODEL, deadline, sig)).to.be.revertedWithCustomError(ctx.escrow, "WrongStatus");
    });

    it("follows a rotated oracle key", async function () {
      const ctx = await loadFixture(deploy);
      const id = await claimFor(ctx, ctx.alice);
      await ctx.escrow.setRiskOracle(ctx.carol.address);
      const deadline = (await time.latest()) + 600;
      await expect(ctx.escrow.settleClaim(id, 0, MODEL, deadline, await signRisk(ctx.oracle, ctx.escrow, id, 0, deadline))).to.be.revertedWithCustomError(ctx.escrow, "BadSignature");
      await expect(ctx.escrow.settleClaim(id, 0, MODEL, deadline, await signRisk(ctx.carol, ctx.escrow, id, 0, deadline))).to.changeEtherBalance(ctx.alice, REWARD);
    });

    it("matches the on-chain digest helper", async function () {
      const ctx = await loadFixture(deploy);
      const deadline = 1_900_000_000;
      const { chainId } = await ethers.provider.getNetwork();
      const domain = { name: "FraudAwareEscrow", version: "1", chainId, verifyingContract: ctx.escrow.target };
      const types = { RiskAssessment: [
        { name: "claimId", type: "uint256" }, { name: "riskScore", type: "uint16" },
        { name: "modelVersion", type: "bytes32" }, { name: "deadline", type: "uint64" } ] };
      const local = ethers.TypedDataEncoder.hash(domain, types, { claimId: 7, riskScore: 4242, modelVersion: MODEL, deadline });
      expect(await ctx.escrow.riskDigest(7, 4242, MODEL, deadline)).to.equal(local);
    });
  });
});
