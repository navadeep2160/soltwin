# SolTwin v9.1 — Solana Consensus Anomaly Detection & Prediction Platform

> **Research Platform for Protocol-Grounded Anomaly Detection on Solana Mainnet**
>
> **Bible Version:** v2.1 | **Scenario Engine:** v1.3 (design complete) | **Status:** Stage 5 — Ready for Implementation

---

## Table of Contents

1. [What is SolTwin?](#what-is-soltwin)
2. [Architecture Overview](#architecture-overview)
3. [Project Status](#project-status)
4. [Prerequisites](#prerequisites)
5. [Installation](#installation)
6. [Data Requirements](#data-requirements)
7. [Configuration](#configuration)
8. [Running the Pipeline](#running-the-pipeline)
9. [Pipeline Outputs](#pipeline-outputs)
10. [Scenario Engine (Stage 5)](#scenario-engine-stage-5)
11. [Troubleshooting](#troubleshooting)
12. [Project Structure](#project-structure)
13. [Contributing](#contributing)
14. [License](#license)
15. [Citations & References](#citations--references)

---

## What is SolTwin?

SolTwin is a **phased research platform** for detecting and predicting consensus anomalies on the Solana blockchain. Unlike generic anomaly detection systems, SolTwin is:

- **Protocol-grounded:** Every feature is derived from Solana consensus rules, not generic statistics
- **Multi-layered:** Raw protocol state (L0) → Derived features (L1) → Heterogeneous graph (L2) → Rule-based detection (S0-S4) → ML models (VGAE/HGT/TGN)
- **Honest about limitations:** Uses the "Honest Boundary Framework" to label every claim with its evidentiary strength
- **Fully reproducible:** Every dataset, baseline, and experiment is versioned with SHA256 checksums

### Detection vs. Prediction (Explicitly Separated)

| Aspect | Detection | Prediction |
|--------|-----------|------------|
| Question | "Is something abnormal happening NOW?" | "Will something abnormal happen in N slots?" |
| Labels | Current slot: S0-S4 | Future window: EVENT/NO_EVENT |
| Metrics | Precision, Recall, F1, AUROC | Lead Time, Time-to-Event, Early Warning |
| Pipeline Stage | Stage 4 (Rules) + Stage 7 (ML) | Stage 7 (TGN) + Stage 9 (Fusion) |

**These are SEPARATE pipelines until Stage 9 Fusion. Never merge them before then.**

---

## Architecture Overview

```
STAGE 0: RAW DATA COLLECTION
  Source: Helius RPC / BigQuery / Old Faithful (historical)
  Output: votes_valid.parquet, blocks.parquet, validators.parquet
  ↓
STAGE 1: L0 EXTRACTION
  Components: extractor.py, vote_decoder.py, stake_snapshot.py
  Output: L0Record (slot, blockhash, parent_slot, block_time, leader,
          tx_count, is_empty, vote_txs: Tuple[VoteTx, ...], block_known)
  ↓
STAGE 2: L1 FEATURE ENGINEERING
  Components: engine.py, delta.py, qa.py, raw_store.py
  Output: L1Record (18 derived features + z-scores + deltas + percentiles)
  ↓
STAGE 3: L2 HETEROGENEOUS GRAPH
  Components: fast_builder.py, slow_engine.py, snapshot_manager.py
  Output: HeteroData (PyG) with versioned snapshots
  ↓
STAGE 4: RULE DETECTOR (S0-S4)
  Components: rule_based.py, evidence_model.py
  Output: Stage (S0-S4) + triggered_rules + evidence
  ↓
STAGE 5: SCENARIO ENGINE v1.3 ← CURRENT POSITION
  Components: scenario_library, scenario_planner, l0_overlay, l0_reconstructor,
             protocol_operations, structural_validator, behavioral_validator,
             scientific_validator, label_generator, scenario_exporter
  Philosophy: Protocol-state mutation → recompute features → rebuild graph →
              run Rule Engine → generate ground truth
  ↓
STAGE 6: DATASET BUILDER (MIXED DATASETS)
  Output: Datasets A (100% healthy), B (85/15), C (50/50), D (70/30)
  ↓
STAGE 7: ML MODELS (VGAE → HGT → TGN)
  ↓
STAGE 8: EVIDENCE MODEL (Immutable Contract)
  ↓
STAGE 9: FUSION
  ↓
STAGES 10-13: Agents, Generative, Digital Twin, Live Monitoring
```

### The Honest Boundary Framework

Every output is labeled with its evidentiary strength:

| Label | Meaning | Confidence |
|-------|---------|------------|
| "Detects validator behavior anomaly" | Historical/mainnet data validates | **HIGH** |
| "Detects consensus stress" | Academic validation | **HIGH** |
| "Detects economic pressure" | Protocol design gap | **HIGH** |
| "Detects infrastructure degradation" | Academic + incident validation | **HIGH** |
| "Behavioral approximation" | Public RPC cannot reconstruct internals | **MEDIUM** — documented limitations |
| "Theoretical / needs more data" | No confirmed incidents | **LOW** — thesis discussion only |

---

## Project Status

| Stage | Component | Status | % Complete |
|-------|-----------|--------|------------|
| 0 | Raw Data Collection | ✅ Complete | 100% |
| 1 | L0 Extraction | ✅ Done | ~95% |
| 2 | L1 Feature Engineering | ✅ Done | ~90% |
| 3 | L2 Graph Construction | ⚠️ Partial | ~80% |
| 4 | Rule Detector (S0-S4) | ⚠️ Partial | ~85% |
| **5** | **Scenario Engine v1.3** | 🆕 **Design Complete** | **0%** |
| 6 | Dataset Builder (Mixed) | ❌ Not Started | 0% |
| 7 | ML Models (VGAE/HGT/TGN) | ❌ Not Started | 0% |
| 8 | Evidence Model | ❌ Not Started | 0% |
| 9 | Fusion | ❌ Not Started | 0% |
| 10-13 | Agents/Generative/Twin/Monitoring | ❌ Not Started | 0% |

**Current Position:** Stage 5 — Scenario Engine v1.3 design is frozen and ready for implementation.

**DO NOT START ML TRAINING until Scenario Engine produces versioned mixed datasets.**

---

## Prerequisites

### System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| OS | Ubuntu 22.04 / WSL2 | Ubuntu 24.04 / WSL2 |
| RAM | 16 GB | 32 GB |
| Disk | 50 GB free | 100 GB free |
| Python | 3.11 | 3.11.15 |
| GPU | Not required for pipeline | CUDA-capable for ML training |

### Required Tools

```bash
# UV (Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Git
git --version  # >= 2.40

# Optional: DuckDB CLI for data inspection
# https://duckdb.org/docs/installation/
```

### Python Dependencies

All dependencies are managed by `uv` via `pyproject.toml`. Key packages:

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | >=2.0 | Data processing |
| pyarrow | >=15.0 | Parquet I/O |
| torch | >=2.2 | ML framework |
| torch-geometric | >=2.5 | Graph neural networks |
| networkx | >=3.2 | Graph construction |
| numpy | >=1.26 | Numerical computing |
| pyyaml | >=6.0 | Scenario configs |
| duckdb | >=0.10 | SQL analytics |

---

## Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url> solana
cd solana
```

### 2. Create Virtual Environment with UV

```bash
uv venv --python 3.11
source .venv/bin/activate  # Linux/WSL
# OR
.venv\Scripts\activate  # Windows
```

### 3. Install Dependencies

```bash
uv pip install -e .
```

### 4. Verify Installation

```bash
uv run python -c "import src; print('SolTwin v9.1 installed successfully')"
```

---

## Data Requirements

### Critical: SolTwin does NOT include raw blockchain data

You must download or collect the following data files. **Place them in the `data/` directory** (created automatically on first run, or create it manually).

### Required Data Files

#### 1. `votes_valid.parquet` — Vote Transactions

| Column | Type | Description |
|--------|------|-------------|
| `signature` | string | Transaction signature |
| `slot` | int64 | **Execution slot** (not vote slot) |
| `vote_slot` | int64 | Slot being voted for |
| `vote_account` | string | Vote account pubkey |
| `voter_identity` | string | Validator identity pubkey |
| `vote_hash` | string | Vote hash (bank hash) |
| `latency_ms` | int64 | Vote latency (may be in nanoseconds — see note below) |
| `confirmation_status` | string | "processed", "confirmed", or "finalized" |
| `stake` | int64 | Activated stake (lamports) — **must be joined from validators table** |

**How to obtain:**
- **Helius API:** Use `getSignaturesForAddress` + `getTransaction` for vote accounts
- **BigQuery:** `solana-mainnet.crypto_solana.vote_transactions`
- **Old Faithful:** Historical archive (https://old-faithful.net/)

**Expected size:** 2B+ rows, ~4 GB for 1 epoch

**⚠️ IMPORTANT:** The `votes_valid.parquet` from Helius/BigQuery does **NOT** include the `stake` column. You must join with `validators.parquet` on `voter_identity = identity_pubkey` to get `activated_stake`.

#### 2. `blocks.parquet` — Block Headers

| Column | Type | Description |
|--------|------|-------------|
| `slot` | int64 | Block slot |
| `blockhash` | string | Block hash |
| `parent_slot` | int64 | Parent slot |
| `block_time` | int64 | Unix timestamp |
| `leader` | string | Leader identity pubkey |
| `tx_count` | int64 | Transaction count |

**How to obtain:**
- **Helius API:** `getBlock` with `maxSupportedTransactionVersion=0`
- **BigQuery:** `solana-mainnet.crypto_solana.blocks`

**⚠️ IMPORTANT:** `blocks.parquet` often contains **duplicate rows** (267%+ density observed). The pipeline handles this, but for clean data, use `SELECT DISTINCT *` in your extraction query.

**Expected size:** ~900K rows, ~100 MB for 1 epoch

#### 3. `validators.parquet` — Validator Metadata

| Column | Type | Description |
|--------|------|-------------|
| `identity_pubkey` | string | Validator identity |
| `vote_account` | string | Vote account |
| `activated_stake` | int64 | Stake in lamports |
| `epoch` | int64 | Epoch number |
| `commission` | int64 | Commission rate |
| `version` | string | Client version (optional) |
| `asn` | string | Autonomous System Number (optional) |
| `geo` | string | Geographic location (optional) |

**How to obtain:**
- **Solana CLI:** `solana validators --output json`
- **RPC:** `getVoteAccounts`
- **StakeWiz API:** https://stakewiz.com/ (for geo/version data)

**Expected size:** ~1,000 rows, ~1 MB

### Data Directory Structure

```
data/
├── votes_valid.parquet      # 2B+ rows, ~4 GB
├── blocks.parquet           # ~900K rows, ~100 MB
├── validators.parquet       # ~1,000 rows, ~1 MB
├── training_datasets/       # Auto-created
│   └── healthy_v1.0_10k/    # Generated by pipeline
├── baselines/               # Auto-created
│   └── baseline_v1.0_10k_test/  # Generated by pipeline
└── graph_store/             # Auto-created (L2 snapshots)
```

### Data Collection Scripts

If you have a Helius API key, you can use the collector (Stage 0):

```bash
# Set your API key
export HELIUS_API_KEY="your-key-here"

# Collect a slot range
uv run python -m src.collector --start-slot 430708850 --end-slot 430718849 --output data/
```

**Note:** The collector is Stage 0. If you already have parquet files from BigQuery or other sources, skip this step.

---

## Configuration

### Environment Variables

```bash
# Required for live data collection
export HELIUS_API_KEY="your-helius-api-key"

# Optional: MaxMind GeoIP (for ASN/geo enrichment)
export MAXMIND_LICENSE_KEY="your-maxmind-key"

# Optional: Override default paths
export SOLTWIN_DATA_DIR="/path/to/data"
export SOLTWIN_OUTPUT_DIR="/path/to/output"
```

### Config Files

| File | Purpose |
|------|---------|
| `config/feature_registry.yaml` | Feature definitions, rules, thresholds |
| `config/baseline_builder.yaml` | Baseline computation settings |
| `config/scenarios/*.yaml` | Scenario Engine scenario definitions (Stage 5) |
| `config/severity_profiles.yaml` | Shared severity definitions |

### Key Config: `verify_pipeline.py`

Edit these constants to control the pipeline:

```python
# In verify_pipeline.py
TEST_SLOT_COUNT = 10000      # Number of slots to process
START_SLOT = 430708850       # Starting slot (or None for auto)
DATA_DIR = "data"            # Data directory
```

For a full epoch run (~432,000 slots), set `TEST_SLOT_COUNT = 432000`.

---

## Running the Pipeline

### Quick Start: Verify Pipeline (10,000 slots)

```bash
cd ~/solana
uv run python verify_pipeline.py
```

This runs the complete pipeline:
1. **Phase 1-2:** Load and validate data
2. **Phase 3:** Process slots (L0 → L1 → L2 → Rules)
3. **Phase 4:** Stage distribution report
4. **Phase 5:** QA validation
5. **Phase 6:** Timing analysis
6. **Phase 7:** Per-feature delta analysis
7. **Phase 8:** Baseline status
8. **Phase 9:** Non-S0 slot inspection
9. **Phase 10:** Empirical distributions
10. **Phase 11:** Stage transitions
11. **Phase 12:** Baseline Builder (8 features)
12. **Phase 13:** Dataset Builder (train/val/test splits)

**Expected output:**
```
Dataset built: {
  'canonical': 'data/training_datasets/healthy_v1.0_10k/canonical.parquet',
  'train': 'data/training_datasets/healthy_v1.0_10k/train.parquet',
  'val': 'data/training_datasets/healthy_v1.0_10k/val.parquet',
  'test': 'data/training_datasets/healthy_v1.0_10k/test.parquet',
  'manifest': 'data/training_datasets/healthy_v1.0_10k/manifest.json'
}
```

### Expected Runtime

| Slot Count | Time | Slots/sec |
|------------|------|-----------|
| 10,000 | ~240s | ~41 |
| 100,000 | ~40 min | ~42 |
| 432,000 (1 epoch) | ~3 hours | ~40 |

### Interpreting Results

**Healthy reference dataset should show:**
- S0: ~96-97%
- S1: ~3-4%
- S2: <0.5%
- S3/S4: 0%

**If you see S3/S4 in a healthy dataset:** This indicates a bug (likely `is_empty` logic or threshold calibration). Check the troubleshooting section.

---

## Pipeline Outputs

### Layered Canonical Dataset

```
data/training_datasets/{dataset_id}/
├── manifest.json              # Dataset metadata with full provenance
├── canonical.parquet          # All 10,000 records with 42 columns
├── train.parquet              # 70% — temporal split, contiguous slots
├── val.parquet                # 15% — validation set
├── test.parquet               # 15% — test set
├── quality.json               # Quality report
├── l0_records.parquet         # Raw protocol state (NEW — for Scenario Engine)
├── stages.parquet             # Rule engine S0-S4 output
└── graph_snapshots/           # L2 graph data
    ├── {slot}.pt              # PyG HeteroData per snapshot
    └── index.json             # slot → snapshot_id mapping
```

### Baselines

```
data/baselines/{baseline_id}/
├── metadata.json              # Baseline manifest
├── {feature_name}.json        # Per-feature statistics
│   ├── vote_count.json
│   ├── vote_delay_variance.json
│   ├── validator_participation.json
│   ├── stake_concentration.json
│   ├── vote_to_tx_ratio.json
│   ├── leader_diversity.json
│   └── ...
└── summary.csv                # All features in one table
```

### Manifest Format

Every dataset includes a `manifest.json`:

```json
{
  "dataset_id": "healthy_v1.0_10k",
  "schema_version": "dataset_v1.0",
  "baseline_id": "baseline_v1.0_10k_test",
  "slot_range": [430708850, 430718849],
  "split_strategy": "temporal",
  "train_slots": [430708850, 430715849],
  "val_slots": [430715850, 430717349],
  "test_slots": [430717350, 430718849],
  "total_samples": 10000,
  "stage_distribution": {
    "S0": 9661,
    "S1": 325,
    "S2": 14
  },
  "feature_count": 15,
  "feature_names": [
    "vote_count", "vote_hash_diversity", "largest_fork_stake_share",
    "validator_participation", "stake_concentration", "network_stake_concentration",
    "empty_slot_rate", "consecutive_empty", "vote_to_tx_ratio",
    "vote_delay_variance", "leader_diversity", "leader_failure_rate",
    "nakamoto_33", "nakamoto_66", "stake_gini"
  ],
  "canonical_checksum": "sha256:...",
  "created_at": "2026-07-12T07:51:59Z"
}
```

---

## Scenario Engine (Stage 5)

> **Status:** Design complete (v1.3), ready for implementation

The Scenario Engine generates protocol-consistent synthetic anomalies by:
1. Mutating raw L0 protocol state (not derived features)
2. Recomputing all L1 features through the existing engine
3. Rebuilding L2 graphs
4. Running the Rule Engine for stage assignment
5. Generating experiment_truth + rule_observation labels

### The 6 Scenario Families

| # | Scenario | What It Simulates | Protocol Operation |
|---|----------|-------------------|-------------------|
| 1 | `vote_latency` | TVC gaming, network delays | `DelayValidatorVotes` |
| 2 | `leader_failure` | Leader unavailable | `SuppressLeaderBlock` + `DropValidatorVotes` |
| 3 | `low_stake_validator_failure` | Small validators offline | `DropLowStakeValidatorVotes` |
| 4 | `fork_persistence` | Competing blocks, vote splits | `CreateCompetingBlock` |
| 5 | `participation_degradation` | Mass validator failure | `DropRandomValidatorVotes` |
| 6 | `transaction_scheduling_pressure` | Congestion, scheduler contention | `IncreaseNonVoteTransactions` + `DelayVoteLanding` |

### Dataset Generation Strategy

| Dataset | Scenarios | Healthy % | Anomaly % | Purpose |
|---------|-----------|-----------|-----------|---------|
| **A** | None (control) | 100% | 0% | Baseline, regression test |
| **B** | All 6, mild only | 85% | 15% | Early-warning evaluation |
| **C** | All 6, severe only | 50% | 50% | Robustness evaluation |
| **D** | All 6, all severities | 70% | 30% | Final benchmark |

**Control Check:** Dataset A must produce 100% S0 with ZERO overlays. If not, it's a regression.

### Running the Scenario Engine (When Implemented)

```bash
# Generate mixed dataset
uv run python -m src.scenario_engine \
    --dataset-id healthy_v1.0_10k \
    --scenarios all \
    --seed 42 \
    --output mixed_v1.3_10k
```

---

## Troubleshooting

### Common Issues

#### 1. `FileExistsError: Dataset already exists`

```bash
# Remove old dataset and rerun
rm -rf data/training_datasets/healthy_v1.0_10k
uv run python verify_pipeline.py
```

#### 2. `KeyError: 'feature_name'` in BaselineLoader

**Cause:** Non-feature JSON files (`quality.json`, `correlation_matrix.json`) in baseline directory.

**Fix:** Already fixed in current version. If you see this, update `baseline_loader.py` to skip non-feature files:

```python
SKIP_FILES = {
    "metadata.json", "quality.json", "missing_features.json",
    "correlation_matrix.json", "top_correlations.json"
}
```

#### 3. `network_stake_concentration` 100% missing

**Cause:** `hasattr()` cache bug in `l1/engine.py`.

**Fix:** Change line 104 from:
```python
if not hasattr(self, '_network_stake_concentration'):
```
to:
```python
if self._network_stake_concentration is None:
```

#### 4. High S4 false positives (>10%)

**Cause:** `is_empty` logic using vote count instead of blockhash.

**Fix:** Ensure `is_empty` is set by:
```python
is_empty = block_info.get("blockhash") is None  # CORRECT
# NOT: is_empty = len(vote_txs) == 0  # WRONG
```

#### 5. `latency_ms` values are ~11 million

**Cause:** Field is in **nanoseconds or cumulative time**, not milliseconds.

**Workaround:** The pipeline handles this as-is. For correct units, divide by 1,000,000 in post-processing.

#### 6. `blocks.parquet` has duplicate rows

**Cause:** Multiple RPC responses for same slot.

**Fix:** Add `SELECT DISTINCT *` to your extraction query, or the pipeline deduplicates internally.

### Performance Issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| Very slow L2 build (>100s for 10k slots) | Graph not evicting old slots | Check window eviction logic in `fast_builder.py` |
| High memory usage | Graph growing unbounded | Verify `max_slots_in_graph` is set |
| Chunk overhead >50% | Slow vote indexing | Pre-index votes by execution slot |

### Getting Help

1. Check the **Bible** (`SolTwin_v9.1_Agent_Bible_v2.1.md`) for architecture decisions
2. Check **Weekly Progress Report** (`SolTwin_Weekly_Progress_Report_2026-07-12.md`) for known issues
3. Run with verbose logging: `uv run python verify_pipeline.py --verbose`

---

## Project Structure

```
solana/
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── models.py              # L0Record, VoteTx, L1Record dataclasses
│   ├── l0/
│   │   ├── __init__.py
│   │   ├── extractor.py           # L0 extraction from parquet
│   │   ├── vote_decoder.py        # Vote transaction decoding
│   │   └── stake_snapshot.py      # Stake map building
│   ├── l1/
│   │   ├── __init__.py
│   │   ├── engine.py              # L1 feature computation
│   │   ├── delta.py               # Delta/z-score computation
│   │   └── qa.py                  # Quality assurance checks
│   ├── l2/
│   │   ├── __init__.py
│   │   ├── fast_builder.py        # Graph construction (every 10 slots)
│   │   ├── slow_engine.py         # Graph enrichment (every epoch)
│   │   └── snapshot_manager.py    # Versioned snapshot storage
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── rule_based.py          # S0-S4 rule detector
│   │   └── evidence_model.py      # Evidence collection
│   ├── dataset_builder/
│   │   ├── __init__.py
│   │   ├── builder.py             # Dataset builder
│   │   ├── baseline_builder.py    # Statistical baseline computation
│   │   ├── baseline_loader.py     # Baseline loading
│   │   ├── baseline_writer.py     # Baseline writing
│   │   ├── dataset_extractor.py   # Canonical record extraction
│   │   ├── dataset_validator.py   # Dataset validation
│   │   ├── dataset_writer.py      # Dataset writing
│   │   ├── dataset_splitter.py    # Temporal train/val/test split
│   │   └── canonical_schema.py    # Canonical record schema
│   ├── feature_store/
│   │   ├── __init__.py
│   │   └── registry.py            # Feature registry (18 features, 8 rules)
│   ├── scenario_engine/           # STAGE 5 — Design complete, not yet implemented
│   │   ├── __init__.py
│   │   ├── core/
│   │   ├── library/
│   │   ├── planning/
│   │   ├── execution/
│   │   ├── validation/
│   │   └── export/
│   └── collector/                  # STAGE 0 — Data collection
│       └── __init__.py
├── config/
│   ├── feature_registry.yaml
│   ├── baseline_builder.yaml
│   └── scenarios/                  # Scenario YAML configs (Stage 5)
│       ├── vote_latency.yaml
│       ├── leader_failure.yaml
│       ├── low_stake_validator_failure.yaml
│       ├── fork_persistence.yaml
│       ├── participation_degradation.yaml
│       └── transaction_scheduling_pressure.yaml
├── data/                           # Data directory (not in git)
│   ├── votes_valid.parquet         # YOU MUST PROVIDE THIS
│   ├── blocks.parquet              # YOU MUST PROVIDE THIS
│   ├── validators.parquet          # YOU MUST PROVIDE THIS
│   ├── training_datasets/          # Auto-generated
│   ├── baselines/                  # Auto-generated
│   └── graph_store/                # Auto-generated
├── tests/
├── docs/
│   ├── SolTwin_v9.1_Agent_Bible_v2.1.md
│   └── SolTwin_Weekly_Progress_Report_2026-07-12.md
├── verify_pipeline.py              # Main verification script
├── pyproject.toml                  # UV project config
└── README.md                       # This file
```

---

## Contributing

### Agent Anti-Hallucination Checklist

Before any code changes, verify:

- [ ] I am NOT adding new models (GCN, GAT, LSTM, GraphCL)
- [ ] I am NOT merging Detection + Prediction pipelines
- [ ] I am NOT removing any of the 4 validation sources
- [ ] I am NOT skipping the Scenario Engine stage
- [ ] I am NOT feeding raw ML outputs to Agents/Generative
- [ ] I am NOT assuming thresholds — I derive from historical distributions
- [ ] I am NOT calling S0-S4 "ML outputs" — they are operational stages
- [ ] I am NOT building component-specific graphs — L2 is canonical
- [ ] I am NOT using "ground truth" for simulation — use "experiment_truth"
- [ ] I am NOT claiming the twin is bit-for-bit accurate — it "approximates"
- [ ] I am NOT generating synthetic data with feature mutation — use protocol operations
- [ ] I am NOT writing conclusions in Report Generator — human only
- [ ] I am versioning all datasets, features, graphs, scenarios, and experiments
- [ ] I am including uncertainty on every output
- [ ] I am separating Rule Evidence (deterministic) from ML Scores (probabilistic) until Fusion
- [ ] I am using TEMPORAL splits for datasets — NEVER random shuffle
- [ ] I am computing ALL required baseline statistics
- [ ] I am using UUID for snapshot_ids — NEVER sequential numbers
- [ ] I am validating every snapshot before storage
- [ ] I am documenting behavioral approximations and limitations honestly

**If any checkbox fails, STOP and escalate.**

---

## License

[Your License Here]

---

## Citations & References

### Academic Papers

| Paper | Citation | Relevance |
|-------|----------|-----------|
| Kniep et al. ICDCN 2024 | *Byzantine Attacks in Solana* | Epsilon stake duplicate block attack |
| Gramoli et al. Middleware 2025 | *STABL: Blockchain Failure Sensitivity* | Solana cannot recover from transient failures |
| Gramoli et al. 2026 | *Solana Partition Recovery* | Context for leader failure scenarios |

### Industry Sources

| Source | URL | Relevance |
|--------|-----|-----------|
| Solana Post-Mortems | https://solana.com/news | Historical incident validation |
| Jito Economic Analysis 2025 | https://jito.network/ | MEV bundle market dynamics |
| Helius Blog | https://helius.xyz/blog | Fee markets, RPC issues |
| Triton 2026 | https://triton.one/ | SWQoS changes, connection churn |
| Eclipse Labs 2024 | https://eclipse.builders/ | Fee market non-determinism |

### Protocol Specifications

| Spec | Status | Relevance |
|------|--------|-----------|
| SIMD-0326 (Alpenglow) | Approved Sep 2025 | Consensus upgrade |
| TVC (Timely Vote Credits) | Active since epoch 585+ | Vote latency gaming |
| SWQoS (Agave 4.0+) | Dynamic activation at 95% | Stake-weighted quality of service |

---

## Contact

[Your Contact Information]

---

*Last Updated: 2026-07-13*
*Bible Version: v2.1*
*Scenario Engine: v1.3 (design complete)*
*Pipeline Status: Stage 5 — Ready for Implementation*
