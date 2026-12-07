"""Canonical field names and enums shared by the BookAlpha contracts."""

from __future__ import annotations

from enum import Enum
from typing import Final

AVAILABLE_FIELDS: Final[tuple[str, ...]] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vwap",
    "amount",
    "turnover",
    "market_cap",
    "industry",
    "is_limit_up",
    "is_limit_down",
    "is_suspended",
)

# These fields are reserved for backtests and diagnostics.
AUXILIARY_FIELDS: Final[tuple[str, ...]] = (
    "is_st",
    "next_open_limit_up",
    "next_open_limit_down",
    "next_open_suspended",
)


class SplitMode(str, Enum):
    TRAIN = "train"
    VALID = "valid"
    TEST = "test"
    EVOLUTION = "evolution"


class LibraryType(str, Enum):
    ALPHA_IDEA = "alpha_idea"
    REMEDIATION = "remediation"


class FactorFamily(str, Enum):
    REVERSAL = "reversal"
    MOMENTUM = "momentum"
    VOLATILITY = "volatility"
    LIQUIDITY = "liquidity"
    VOLUME_PRICE = "volume_price"
    HIGHER_MOMENT = "higher_moment"
    STRUCTURE = "structure"
    RISK_CONTROL = "risk_control"


class Transferability(str, Enum):
    DIRECT = "direct"
    PROXYABLE = "proxyable"
    NON_TRANSFERABLE = "non_transferable"


class DecaySymptom(str, Enum):
    OVERFIT_DROP = "OVERFIT_DROP"
    SIGN_FLIP = "SIGN_FLIP"
    TEMPORAL_DECAY = "TEMPORAL_DECAY"
    FAST_HORIZON_DECAY = "FAST_HORIZON_DECAY"
    TOO_SLOW_LAG = "TOO_SLOW_LAG"
    REGIME_SENSITIVE = "REGIME_SENSITIVE"
    HIGH_VOL_CRASH = "HIGH_VOL_CRASH"
    STYLE_BETA_DRIFT = "STYLE_BETA_DRIFT"
    INDUSTRY_CONCENTRATION = "INDUSTRY_CONCENTRATION"
    COST_EROSION = "COST_EROSION"
    ILLIQUID_LIMIT_TRAP = "ILLIQUID_LIMIT_TRAP"
    OUTLIER_NONLINEAR = "OUTLIER_NONLINEAR"
    SHORT_SIDE_ONLY = "SHORT_SIDE_ONLY"
    NON_MONOTONIC = "NON_MONOTONIC"
    HIGH_REDUNDANCY = "HIGH_REDUNDANCY"


class DerivationType(str, Enum):
    REPLICATION = "replication"
    PROXY_ADAPTATION = "proxy_adaptation"
    CROSS_SYNTHESIS = "cross_synthesis"
    STRUCTURAL_TWIST = "structural_twist"
    FIRST_PRINCIPLES = "first_principles"


class CriticDecision(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class RejectReasonCategory(str, Enum):
    NONE = "none"
    CITATION_HALLUCINATION = "citation_hallucination"
    LAZY_REPLICATION = "lazy_replication"
    WEAK_PROXY = "weak_proxy"
    PARAM_TWEAKING = "param_tweaking"
    LOGIC_FLAW = "logic_flaw"
    DATA_UNAVAILABLE = "data_unavailable"


class AgentDecision(str, Enum):
    ACCEPT = "ACCEPT"
    REFINE = "REFINE"
    ABANDON = "ABANDON"


class NodeStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    SANDBOX_FAILED = "SANDBOX_FAILED"
    DIAGNOSED = "DIAGNOSED"
    ACCEPTED = "ACCEPTED"
    REFINED = "REFINED"
    REVERTED = "REVERTED"
    ABANDONED = "ABANDONED"
