"""
SolTwin v8.1 — L2 Slow Engine
Batch centrality, modularity, geographic concentration per epoch.
"""

import logging
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd

from src.core.models import L2Record
from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class L2SlowEngine:
    """Compute expensive L2 metrics on batch/epoch boundaries."""

    def __init__(self):
        self.config = get_config()
        self._asn_data: Optional[pd.DataFrame] = None
        self._version_data: Optional[pd.DataFrame] = None

    def load_asn_data(self, path: Optional[str] = None) -> None:
        """Load ASN mapping for geographic concentration."""
        path = path or str(self.config.source.asn_features)
        try:
            self._asn_data = pd.read_parquet(path)
            logger.info(f"Loaded ASN data: {len(self._asn_data)} entries")
        except FileNotFoundError:
            logger.warning(f"ASN data not found at {path}, geographic_concentration will be 0")
            self._asn_data = None

    def compute_geographic_concentration(
        self,
        validator_influence: Dict[str, float],
    ) -> float:
        """
        Gini coefficient of stake by ASN/region.
        Higher = more centralized geographically.
        """
        if self._asn_data is None or not validator_influence:
            return 0.0

        # Map validators to regions
        validator_regions: Dict[str, str] = {}
        if "vote_account" in self._asn_data.columns and "asn" in self._asn_data.columns:
            for _, row in self._asn_data.iterrows():
                validator_regions[str(row["vote_account"])] = str(row.get("asn", "unknown"))

        # Aggregate influence by region
        region_stake: Dict[str, float] = {}
        for val, influence in validator_influence.items():
            region = validator_regions.get(val, "unknown")
            region_stake[region] = region_stake.get(region, 0.0) + influence

        if not region_stake:
            return 0.0

        # Gini coefficient
        values = np.array(list(region_stake.values()))
        values = np.sort(values)
        n = len(values)
        if n == 0 or values.sum() == 0:
            return 0.0

        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n
        return float(max(0.0, gini))

    def compute_version_clustering(
        self,
        validator_influence: Dict[str, float],
    ) -> float:
        """
        Modularity of vote graph by client version.
        Higher = validators cluster by software version (monoculture risk).
        """
        # Placeholder: requires version data from validator_features
        # Returns 0.0 until version data is integrated
        if self._version_data is None:
            return 0.0

        # TODO: Build version-partitioned graph and compute modularity
        return 0.0

    def enrich_l2_records(
        self,
        l2_records: List[L2Record],
    ) -> List[L2Record]:
        """Enrich L2 records with slow-computed metrics."""
        if self._asn_data is None:
            self.load_asn_data()

        enriched = []
        for l2 in l2_records:
            geo_conc = self.compute_geographic_concentration(l2.validator_influence)
            ver_clust = self.compute_version_clustering(l2.validator_influence)

            # Create new L2Record with enriched fields
            enriched.append(L2Record(
                slot=l2.slot,
                vote_concentration=l2.vote_concentration,
                vote_entropy=l2.vote_entropy,
                fork_lifetime=l2.fork_lifetime,
                fork_depth=l2.fork_depth,
                dominant_fork_ratio=l2.dominant_fork_ratio,
                validator_influence=l2.validator_influence,
                geographic_concentration=geo_conc,
                version_clustering=ver_clust,
            ))

        logger.info(f"Enriched {len(enriched)} L2 records with slow metrics")
        return enriched

    def compute_epoch_summary(
        self,
        l2_records: List[L2Record],
    ) -> Dict[str, float]:
        """Compute epoch-level summary statistics."""
        if not l2_records:
            return {}

        entropies = [l2.vote_entropy for l2 in l2_records]
        concentrations = [l2.vote_concentration for l2 in l2_records]

        return {
            "mean_entropy": float(np.mean(entropies)),
            "max_entropy": float(np.max(entropies)),
            "mean_concentration": float(np.mean(concentrations)),
            "min_concentration": float(np.min(concentrations)),
            "slots_with_forks": sum(1 for l2 in l2_records if l2.fork_depth > 1),
            "total_slots": len(l2_records),
        }