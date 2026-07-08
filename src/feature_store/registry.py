"""
SolTwin v8.1 — Feature Registry
Versioned metadata for every feature.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class FeatureMeta:
    """Feature metadata."""
    version: int
    equation: str
    source: str
    dependencies: List[str]
    units: str
    validation_status: str
    last_validated: Optional[str] = None


class FeatureRegistry:
    """Versioned feature registry."""

    def __init__(self, path: Path = Path("config/feature_registry.yaml")):
        self.path = path
        self.features: Dict[str, FeatureMeta] = {}
        if path.exists():
            self.load()

    def load(self) -> None:
        """Load from YAML."""
        with open(self.path) as f:
            data = yaml.safe_load(f)
        for name, meta in data.get("features", {}).items():
            self.features[name] = FeatureMeta(**meta)

    def save(self) -> None:
        """Save to YAML."""
        data = {
            "features": {
                name: {
                    "version": meta.version,
                    "equation": meta.equation,
                    "source": meta.source,
                    "dependencies": meta.dependencies,
                    "units": meta.units,
                    "validation_status": meta.validation_status,
                    "last_validated": meta.last_validated,
                }
                for name, meta in self.features.items()
            }
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def register(
        self,
        name: str,
        equation: str,
        source: str,
        dependencies: List[str],
        units: str,
    ) -> None:
        """Register new feature."""
        self.features[name] = FeatureMeta(
            version=1,
            equation=equation,
            source=source,
            dependencies=dependencies,
            units=units,
            validation_status="PENDING",
        )
        self.save()

    def validate(self, name: str) -> None:
        """Mark feature as validated."""
        if name not in self.features:
            raise KeyError(f"Feature '{name}' not registered")
        self.features[name].validation_status = "VALIDATED"
        self.features[name].last_validated = datetime.utcnow().isoformat()
        self.save()

    def get(self, name: str) -> FeatureMeta:
        """Get feature metadata."""
        if name not in self.features:
            raise KeyError(f"Feature '{name}' not found")
        return self.features[name]