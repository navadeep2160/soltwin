"""SolTwin v9.1 — Dataset Builder Package

Model-agnostic dataset construction from SolTwin pipeline outputs.

Pipeline:
    Extractor → Validator → Splitter → Writer

    Canonical Dataset (Parquet + Manifest)
        │
        ├── PyTorchExporter
        ├── PyGDataExporter
        ├── PyGHeteroExporter
        ├── TGNExporter
        ├── NumPyExporter
        ├── CSVExporter
        └── ParquetExporter
"""

from .canonical_schema import CanonicalRecord, DatasetManifest
from .dataset_extractor import DatasetExtractor
from .dataset_validator import DatasetValidator
from .dataset_splitter import DatasetSplitter
from .dataset_writer import DatasetWriter
from .dataset_loader import DatasetLoader
from .dataset_builder import DatasetBuilder

__all__ = [
    "CanonicalRecord",
    "DatasetManifest",
    "DatasetExtractor",
    "DatasetValidator",
    "DatasetSplitter",
    "DatasetWriter",
    "DatasetLoader",
    "DatasetBuilder",
]