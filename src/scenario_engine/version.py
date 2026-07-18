"""Scenario Engine version constants.

All version strings are centralized here to prevent drift across modules.
Every dataclass that needs a schema_version imports from this module.
"""

ENGINE_VERSION = "1.3.0"
SCHEMA_VERSION = "1.3.0"
MANIFEST_VERSION = "1.3.0"
CONFIG_VERSION = "1.3.0"
VALIDATION_VERSION = "1.3.0"
REPORT_VERSION = "1.3.0"

# Protocol version this engine targets (Tower BFT era)
PROTOCOL_VERSION = "solana_tower_bft_2024"
ALPENGLOW_PROTOCOL_VERSION = "solana_alpenglow_2026"

# Feature compatibility — immutable tuples
SUPPORTED_L0_SCHEMAS = (
    "l0_v1.0",
    "l0_v2.0",
)
SUPPORTED_L1_SCHEMAS = (
    "l1_v1.0",
    "l1_v1.1",
)
SUPPORTED_L2_SCHEMAS = (
    "l2_v1.0",
    "l2_v2.0",
    "l2_v2.1",
)