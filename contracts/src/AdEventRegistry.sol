// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {Ownable} from "@openzeppelin/contracts/access/Ownable.sol";

/// @title AdEventRegistry
/// @notice On-chain log of ad impressions, clicks and conversions.
/// @dev Impressions and clicks are reported in batches by trusted reporters (ad servers /
///      publisher SDK relayers). Conversions can be reported or recorded directly by the
///      converting wallet. Events are the raw material of the off-chain interaction graph;
///      only conversion counts are kept in storage because the escrow needs them.
contract AdEventRegistry is Ownable {
    enum Kind {
        Impression,
        Click,
        Conversion
    }

    struct AdEventInput {
        uint64 campaignId;
        address publisher;
        address wallet;
        Kind kind;
        uint64 timestamp;
    }

    /// @notice Reports older than this are rejected, so history cannot be rewritten late.
    uint64 public constant MAX_BACKDATE = 7 days;
    /// @notice Small allowance for clock drift between the reporter and the chain.
    uint64 public constant MAX_FUTURE_DRIFT = 5 minutes;
    uint256 public constant MAX_BATCH = 500;

    mapping(address => bool) public isReporter;
    mapping(address => bool) public isPublisher;
    /// campaignId => wallet => number of conversions recorded
    mapping(uint256 => mapping(address => uint32)) public conversions;
    /// campaignId => kind => total events
    mapping(uint256 => mapping(Kind => uint64)) public eventCount;

    event ReporterSet(address indexed reporter, bool allowed);
    event PublisherRegistered(address indexed publisher, string metadataURI);
    event AdEvent(
        uint64 indexed campaignId,
        address indexed publisher,
        address indexed wallet,
        Kind kind,
        uint64 timestamp,
        address reporter
    );

    error NotReporter();
    error UnknownPublisher(address publisher);
    error BadTimestamp(uint64 timestamp);
    error BatchTooLarge(uint256 size);
    error ZeroAddress();

    constructor(address initialOwner) Ownable(initialOwner) {}

    modifier onlyReporter() {
        if (!isReporter[msg.sender]) revert NotReporter();
        _;
    }

    function setReporter(address reporter, bool allowed) external onlyOwner {
        if (reporter == address(0)) revert ZeroAddress();
        isReporter[reporter] = allowed;
        emit ReporterSet(reporter, allowed);
    }

    /// @notice A publisher (website, dApp, quest page) registers itself.
    function registerPublisher(string calldata metadataURI) external {
        isPublisher[msg.sender] = true;
        emit PublisherRegistered(msg.sender, metadataURI);
    }

    /// @notice Batch-report impressions, clicks or conversions observed off-chain.
    function logEvents(AdEventInput[] calldata items) external onlyReporter {
        uint256 n = items.length;
        if (n > MAX_BATCH) revert BatchTooLarge(n);
        for (uint256 i; i < n; ++i) {
            AdEventInput calldata e = items[i];
            if (e.wallet == address(0)) revert ZeroAddress();
            _record(e.campaignId, e.publisher, e.wallet, e.kind, e.timestamp);
        }
    }

    /// @notice A wallet records its own conversion (e.g. it completed the quest on-chain).
    function recordConversion(uint64 campaignId, address publisher) external {
        _record(campaignId, publisher, msg.sender, Kind.Conversion, uint64(block.timestamp));
    }

    function _record(uint64 campaignId, address publisher, address wallet, Kind kind, uint64 ts) private {
        if (!isPublisher[publisher]) revert UnknownPublisher(publisher);
        if (ts + MAX_BACKDATE < block.timestamp || ts > block.timestamp + MAX_FUTURE_DRIFT) {
            revert BadTimestamp(ts);
        }
        unchecked {
            eventCount[campaignId][kind] += 1;
            if (kind == Kind.Conversion) conversions[campaignId][wallet] += 1;
        }
        emit AdEvent(campaignId, publisher, wallet, kind, ts, msg.sender);
    }
}
