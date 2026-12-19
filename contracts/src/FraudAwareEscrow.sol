// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";
import {EIP712} from "@openzeppelin/contracts/utils/cryptography/EIP712.sol";
import {ECDSA} from "@openzeppelin/contracts/utils/cryptography/ECDSA.sol";

interface IAdEventRegistry {
    function isPublisher(address publisher) external view returns (bool);
    function conversions(uint256 campaignId, address wallet) external view returns (uint32);
}

/// @title FraudAwareEscrow
/// @notice Holds advertiser budgets and releases rewards according to an off-chain fraud score.
/// @dev Flow: advertiser funds a campaign -> a wallet with a recorded conversion submits a claim
///      (the reward is reserved) -> the risk oracle signs an EIP-712 risk assessment -> anyone
///      relays it with settleClaim. Below `approveBelow` the reward is paid, at or above
///      `blockAtOrAbove` it is rejected and the reserve returns to the budget, and in between the
///      claim enters a challenge window in which the advertiser can dispute it or the arbiter
///      (owner) can resolve it. If nobody disputes, anyone can finalize it after the window.
contract FraudAwareEscrow is Ownable, ReentrancyGuard, EIP712 {
    using ECDSA for bytes32;

    uint16 public constant SCORE_SCALE = 10_000; // risk scores are in basis points
    uint32 public constant MAX_CHALLENGE_WINDOW = 30 days;

    enum Status {
        None,
        Pending, // waiting for a risk score
        Challenged, // suspicious, inside the challenge window
        Approved, // paid
        Rejected // blocked, reserve released back to the campaign
    }

    struct Campaign {
        address advertiser;
        uint96 rewardPerClaim;
        uint128 available; // unreserved budget
        uint128 reserved; // locked by pending / challenged claims
        uint16 approveBelow; // score < approveBelow  -> pay
        uint16 blockAtOrAbove; // score >= blockAtOrAbove -> reject
        uint32 challengeWindow; // seconds
        bool active;
    }

    struct Claim {
        uint64 campaignId;
        address claimant;
        address publisher;
        uint96 amount;
        Status status;
        uint16 riskScore;
        uint40 submittedAt;
        uint40 challengeEndsAt;
        bytes32 modelVersion;
    }

    bytes32 public constant RISK_TYPEHASH =
        keccak256("RiskAssessment(uint256 claimId,uint16 riskScore,bytes32 modelVersion,uint64 deadline)");

    IAdEventRegistry public immutable registry;
    address public riskOracle;

    uint64 public campaignCount;
    uint256 public claimCount;
    mapping(uint256 => Campaign) public campaigns;
    mapping(uint256 => Claim) public claims;
    /// campaignId => wallet => already claimed
    mapping(uint256 => mapping(address => bool)) public hasClaimed;

    event RiskOracleSet(address indexed oracle);
    event CampaignCreated(
        uint64 indexed campaignId,
        address indexed advertiser,
        uint96 rewardPerClaim,
        uint16 approveBelow,
        uint16 blockAtOrAbove,
        uint32 challengeWindow
    );
    event CampaignFunded(uint64 indexed campaignId, uint256 amount);
    event CampaignWithdrawn(uint64 indexed campaignId, uint256 amount);
    event CampaignStatus(uint64 indexed campaignId, bool active);
    event ClaimSubmitted(
        uint256 indexed claimId, uint64 indexed campaignId, address indexed claimant, address publisher, uint96 amount
    );
    event ClaimScored(uint256 indexed claimId, uint16 riskScore, bytes32 modelVersion, Status status);
    event ClaimChallenged(uint256 indexed claimId, uint40 challengeEndsAt);
    event ClaimDisputed(uint256 indexed claimId, address indexed by);
    event ClaimPaid(uint256 indexed claimId, address indexed claimant, uint256 amount);
    event ClaimRejected(uint256 indexed claimId);

    error ZeroAddress();
    error BadThresholds();
    error NotAdvertiser();
    error CampaignInactive();
    error InsufficientBudget();
    error UnknownPublisher();
    error NoConversion();
    error AlreadyClaimed();
    error WrongStatus(Status current);
    error SignatureExpired();
    error BadSignature();
    error BadScore();
    error WindowOpen();
    error WindowClosed();
    error TransferFailed();

    constructor(address initialOwner, IAdEventRegistry registry_, address riskOracle_)
        Ownable(initialOwner)
        EIP712("FraudAwareEscrow", "1")
    {
        if (address(registry_) == address(0) || riskOracle_ == address(0)) revert ZeroAddress();
        registry = registry_;
        riskOracle = riskOracle_;
        emit RiskOracleSet(riskOracle_);
    }

    // ------------------------------------------------------------------ admin

    function setRiskOracle(address oracle) external onlyOwner {
        if (oracle == address(0)) revert ZeroAddress();
        riskOracle = oracle;
        emit RiskOracleSet(oracle);
    }

    // -------------------------------------------------------------- campaigns

    function createCampaign(uint96 rewardPerClaim, uint16 approveBelow, uint16 blockAtOrAbove, uint32 challengeWindow)
        external
        payable
        returns (uint64 campaignId)
    {
        if (approveBelow > blockAtOrAbove || blockAtOrAbove > SCORE_SCALE || challengeWindow > MAX_CHALLENGE_WINDOW) {
            revert BadThresholds();
        }
        campaignId = ++campaignCount;
        campaigns[campaignId] = Campaign({
            advertiser: msg.sender,
            rewardPerClaim: rewardPerClaim,
            available: uint128(msg.value),
            reserved: 0,
            approveBelow: approveBelow,
            blockAtOrAbove: blockAtOrAbove,
            challengeWindow: challengeWindow,
            active: true
        });
        emit CampaignCreated(campaignId, msg.sender, rewardPerClaim, approveBelow, blockAtOrAbove, challengeWindow);
        if (msg.value > 0) emit CampaignFunded(campaignId, msg.value);
    }

    function fundCampaign(uint64 campaignId) external payable {
        Campaign storage c = campaigns[campaignId];
        if (c.advertiser == address(0)) revert CampaignInactive();
        c.available += uint128(msg.value);
        emit CampaignFunded(campaignId, msg.value);
    }

    function setCampaignActive(uint64 campaignId, bool active) external {
        Campaign storage c = campaigns[campaignId];
        if (msg.sender != c.advertiser) revert NotAdvertiser();
        c.active = active;
        emit CampaignStatus(campaignId, active);
    }

    /// @notice The advertiser can take back budget that is not reserved by open claims.
    function withdrawBudget(uint64 campaignId, uint128 amount) external nonReentrant {
        Campaign storage c = campaigns[campaignId];
        if (msg.sender != c.advertiser) revert NotAdvertiser();
        if (amount > c.available) revert InsufficientBudget();
        c.available -= amount;
        emit CampaignWithdrawn(campaignId, amount);
        _send(msg.sender, amount);
    }

    // ----------------------------------------------------------------- claims

    /// @notice A wallet with at least one recorded conversion claims its reward.
    function submitClaim(uint64 campaignId, address publisher) external returns (uint256 claimId) {
        Campaign storage c = campaigns[campaignId];
        if (!c.active) revert CampaignInactive();
        if (!registry.isPublisher(publisher)) revert UnknownPublisher();
        if (registry.conversions(campaignId, msg.sender) == 0) revert NoConversion();
        if (hasClaimed[campaignId][msg.sender]) revert AlreadyClaimed();
        uint96 amount = c.rewardPerClaim;
        if (c.available < amount) revert InsufficientBudget();

        hasClaimed[campaignId][msg.sender] = true;
        c.available -= amount;
        c.reserved += amount;

        claimId = ++claimCount;
        claims[claimId] = Claim({
            campaignId: campaignId,
            claimant: msg.sender,
            publisher: publisher,
            amount: amount,
            status: Status.Pending,
            riskScore: 0,
            submittedAt: uint40(block.timestamp),
            challengeEndsAt: 0,
            modelVersion: bytes32(0)
        });
        emit ClaimSubmitted(claimId, campaignId, msg.sender, publisher, amount);
    }

    /// @notice Apply a risk assessment signed by the oracle. Anyone may relay it.
    function settleClaim(
        uint256 claimId,
        uint16 riskScore,
        bytes32 modelVersion,
        uint64 deadline,
        bytes calldata signature
    ) external nonReentrant {
        Claim storage cl = claims[claimId];
        if (cl.status != Status.Pending) revert WrongStatus(cl.status);
        if (block.timestamp > deadline) revert SignatureExpired();
        if (riskScore > SCORE_SCALE) revert BadScore();

        bytes32 digest = _hashTypedDataV4(keccak256(abi.encode(RISK_TYPEHASH, claimId, riskScore, modelVersion, deadline)));
        if (digest.recover(signature) != riskOracle) revert BadSignature();

        Campaign storage c = campaigns[cl.campaignId];
        cl.riskScore = riskScore;
        cl.modelVersion = modelVersion;

        if (riskScore < c.approveBelow) {
            emit ClaimScored(claimId, riskScore, modelVersion, Status.Approved);
            _pay(claimId, cl, c);
        } else if (riskScore >= c.blockAtOrAbove) {
            emit ClaimScored(claimId, riskScore, modelVersion, Status.Rejected);
            _reject(claimId, cl, c);
        } else {
            cl.status = Status.Challenged;
            cl.challengeEndsAt = uint40(block.timestamp + c.challengeWindow);
            emit ClaimScored(claimId, riskScore, modelVersion, Status.Challenged);
            emit ClaimChallenged(claimId, cl.challengeEndsAt);
        }
    }

    /// @notice During the challenge window the advertiser can dispute a suspicious claim.
    function disputeClaim(uint256 claimId) external nonReentrant {
        Claim storage cl = claims[claimId];
        Campaign storage c = campaigns[cl.campaignId];
        if (msg.sender != c.advertiser) revert NotAdvertiser();
        if (cl.status != Status.Challenged) revert WrongStatus(cl.status);
        if (block.timestamp >= cl.challengeEndsAt) revert WindowClosed();
        emit ClaimDisputed(claimId, msg.sender);
        _reject(claimId, cl, c);
    }

    /// @notice The arbiter (owner) can settle a challenged claim early, for example after a review.
    function resolveChallenge(uint256 claimId, bool approve) external onlyOwner nonReentrant {
        Claim storage cl = claims[claimId];
        if (cl.status != Status.Challenged) revert WrongStatus(cl.status);
        Campaign storage c = campaigns[cl.campaignId];
        if (approve) _pay(claimId, cl, c);
        else _reject(claimId, cl, c);
    }

    /// @notice After an undisputed challenge window, anyone can release the reward.
    function finalizeClaim(uint256 claimId) external nonReentrant {
        Claim storage cl = claims[claimId];
        if (cl.status != Status.Challenged) revert WrongStatus(cl.status);
        if (block.timestamp < cl.challengeEndsAt) revert WindowOpen();
        _pay(claimId, cl, campaigns[cl.campaignId]);
    }

    // ------------------------------------------------------------------ views

    function riskDigest(uint256 claimId, uint16 riskScore, bytes32 modelVersion, uint64 deadline)
        external
        view
        returns (bytes32)
    {
        return _hashTypedDataV4(keccak256(abi.encode(RISK_TYPEHASH, claimId, riskScore, modelVersion, deadline)));
    }

    function domainSeparator() external view returns (bytes32) {
        return _domainSeparatorV4();
    }

    // --------------------------------------------------------------- internal

    function _pay(uint256 claimId, Claim storage cl, Campaign storage c) private {
        uint96 amount = cl.amount;
        cl.status = Status.Approved;
        c.reserved -= amount;
        emit ClaimPaid(claimId, cl.claimant, amount);
        _send(cl.claimant, amount);
    }

    function _reject(uint256 claimId, Claim storage cl, Campaign storage c) private {
        uint96 amount = cl.amount;
        cl.status = Status.Rejected;
        c.reserved -= amount;
        c.available += amount;
        emit ClaimRejected(claimId);
    }

    function _send(address to, uint256 amount) private {
        (bool ok,) = to.call{value: amount}("");
        if (!ok) revert TransferFailed();
    }
}
