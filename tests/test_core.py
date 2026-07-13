"""
SolTwin v8.1.1 — Core Model Tests
Immutability, serialization, validation.
"""

import pytest
from dataclasses import FrozenInstanceError

from src.core.models import (
    VoteTx, L0Record, L1Record, L2Record,
    Evidence, Uncertainty, ConfidenceLevel,
    DatasetProvenance,
)


def test_votetx_immutable():
    vt = VoteTx(voter="abc", vote_hash="xyz", vote_slots=(1, 2), stake=100)
    with pytest.raises(FrozenInstanceError):
        vt.voter = "def"


def test_l0record_freezes_vote_txs():
    l0 = L0Record(
        slot=100,
        blockhash="abc",
        parent_slot=99,
        block_time=1234567890,
        leader="leader1",
        tx_count=50,
        vote_txs=(VoteTx("v1", "h1", (100,), 1000),),
    )
    assert isinstance(l0.vote_txs[0], VoteTx)
    with pytest.raises(FrozenInstanceError):
        l0.slot = 200


def test_l1record_freezes_stake_dict():
    l1 = L1Record(slot=100, stake_weighted_votes={"hash1": 1000, "hash2": 2000})
    # Should be MappingProxyType, not mutable dict
    with pytest.raises(TypeError):
        l1.stake_weighted_votes["hash3"] = 3000


def test_l2record_optional_fields():
    l2 = L2Record(slot=100, geographic_concentration=None, version_clustering=None)
    assert l2.geographic_concentration is None
    assert l2.version_clustering is None


def test_evidence_defaults():
    ev = Evidence(
        attack_type="test",
        severity=0.5,
        confidence=ConfidenceLevel("HIGH", 0.8),
        evidence_count=2,
        features=("f1", "f2"),
        triggered_rules=("R1",),
        supporting_models=("Rule",),
        slot=100,
    )
    assert ev.uncertainty.calibration_status == "INSUFFICIENT_DATA"


def test_provenance_verify(tmp_path):
    # Create dummy file
    f = tmp_path / "test.parquet"
    f.write_bytes(b"test data")
    prov = DatasetProvenance(
        parquet_sha256="wrong",
        collection_timestamp=None,  # type: ignore
        slot_range=(1, 10),
        epoch_range=(1, 2),
        validator_count=100,
        preprocessing_version="v1",
    )
    assert prov.verify(f) is False