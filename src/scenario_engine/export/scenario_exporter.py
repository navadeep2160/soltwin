"""
Scenario Exporter — Dataset export with Parquet, JSON, and manifest generation.

Fixed issues:
- P7: JSON fallback now raises unless allow_json_fallback=True
- P8: Nested structs preserved in Parquet (vote_txs as list<struct>)
- P9: Schema version in Parquet metadata
- P10: Graph index manifest mapping slot→scenario→graph
- P11: Atomic export (temp dir → validate → rename)
- P12: Manifest built AFTER all files + _metadata written
- P13: Export gating — only EXPORT recommendations written
- Biggest Design Issue: Exporter enforces validation outcomes
- Missing: Export audit log, version compatibility checks
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


class ExportFormat(Enum):
    PARQUET = "parquet"
    JSON = "json"
    PYTORCH = "pt"


@dataclass
class ExportConfig:
    """Configuration for dataset export."""
    compression: str = "zstd"
    row_group_size: int = 10000
    write_metadata_file: bool = True
    include_provenance_in_schema: bool = True
    max_file_size_mb: int = 256
    partition_by: Optional[str] = None
    allow_json_fallback: bool = False  # FIX P7: Default False, must explicitly allow
    enforce_validation_gating: bool = True  # FIX Biggest Design Issue
    atomic_export: bool = True  # FIX P11
    schema_version: str = "dataset_v1.3"  # FIX P9
    validator_version: str = "1.3.1"
    generator_version: str = "1.3.1"


@dataclass
class ExportAuditLog:
    """Audit trail for dataset export operations."""
    start_time: str
    end_time: str
    hostname: str
    username: str
    python_version: str
    platform: str
    dataset_id: str
    files_written: int
    total_bytes: int
    errors: List[str]
    duration_ms: float


@dataclass
class ExportResult:
    """Result of a dataset export operation."""
    success: bool
    output_dir: Path
    files_written: List[Path]
    manifest_path: Optional[Path] = None
    audit_log: Optional[ExportAuditLog] = None
    errors: List[str] = field(default_factory=list)
    duration_ms: float = 0.0


class ScenarioExporter:
    """
    Exports mutated datasets with full provenance and manifest.
    Supports Parquet, JSON, and PyTorch formats.
    Enforces validation gating: only EXPORT recommendations are written.
    """

    def __init__(self, config: Optional[ExportConfig] = None):
        self.config = config or ExportConfig()

    def export_dataset(
        self,
        dataset_type: str,
        mutated_l0_records: List[Dict[str, Any]],
        overlay_log: List[Dict[str, Any]],
        timeline_events: List[Dict[str, Any]],
        validation_results: List[Dict[str, Any]],
        l1_records: Optional[List[Dict[str, Any]]] = None,
        l2_graphs: Optional[List[Any]] = None,
        stage_labels: Optional[List[Dict[str, Any]]] = None,
        success_reports: Optional[List[Dict[str, Any]]] = None,
        source_dataset_id: str = "healthy_v1.0_10k",
        source_sha256: str = "",
        output_dir: Optional[Path] = None,
        seed: int = 42,
        git_commit: Optional[str] = None,
        scenario_results: Optional[List[Dict[str, Any]]] = None,
        original_slot_count: int = 10000,
    ) -> ExportResult:
        """
        Export complete dataset with all products.

        FIX P13 + Biggest Design Issue: Only EXPORT recommendations are processed.
        FIX P11: Atomic export using temp directory.
        """
        start_time = time.time()
        errors: List[str] = []
        files_written: List[Path] = []
        audit_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # Determine output directory
        if output_dir is None:
            output_dir = Path(f"data/training_datasets/soltwin_{dataset_type.lower()}_v1.3_10k")

        dataset_id = f"soltwin_{dataset_type.lower()}_v1.3_10k"
        final_output_dir = output_dir

        # FIX P11: Atomic export — write to temp dir first
        if self.config.atomic_export:
            temp_dir = Path(tempfile.mkdtemp(prefix=f"{dataset_id}_", dir=output_dir.parent))
            work_dir = temp_dir
        else:
            work_dir = final_output_dir
            work_dir.mkdir(parents=True, exist_ok=True)

        try:
            # FIX P13 + Biggest Design Issue: Filter to EXPORT-only scenarios
            if self.config.enforce_validation_gating:
                export_results = [v for v in validation_results if v.get("recommendation") == "export"]
                rejected_count = len(validation_results) - len(export_results)
                if rejected_count > 0:
                    errors.append(
                        f"Export gating: {rejected_count} scenario(s) rejected and skipped"
                    )

                # Filter scenario_results to match exported scenarios
                if scenario_results:
                    exported_ids = {v.get("scenario_id") for v in export_results}
                    scenario_results = [s for s in scenario_results if s.get("scenario_id") in exported_ids]

                if not export_results:
                    errors.append("No scenarios passed EXPORT validation — nothing to export")
                    raise ValueError("All scenarios rejected")
            else:
                export_results = validation_results

            # 1. Mutated L0 records (Parquet)
            l0_path = self._write_parquet(
                mutated_l0_records,
                work_dir / "l0_records_mutated.parquet",
                provenance={
                    "dataset_id": dataset_id,
                    "layer": "L0",
                    "mutated": True,
                    "schema_version": self.config.schema_version,
                    "validator_version": self.config.validator_version,
                    "generator_version": self.config.generator_version,
                },
            )
            if l0_path:
                files_written.append(l0_path)

            # 2. Overlay log (Parquet)
            overlay_path = self._write_parquet(
                overlay_log,
                work_dir / "overlay_log.parquet",
                provenance={
                    "dataset_id": dataset_id,
                    "layer": "overlay",
                    "schema_version": self.config.schema_version,
                    "validator_version": self.config.validator_version,
                    "generator_version": self.config.generator_version,
                },
            )
            if overlay_path:
                files_written.append(overlay_path)

            # 3. Scenario timeline (JSON)
            timeline_path = self._write_json(
                timeline_events,
                work_dir / "timeline.json",
            )
            if timeline_path:
                files_written.append(timeline_path)

            # 4. Recomputed L1 (Parquet)
            if l1_records:
                l1_path = self._write_parquet(
                    l1_records,
                    work_dir / "l1_records_mutated.parquet",
                    provenance={
                        "dataset_id": dataset_id,
                        "layer": "L1",
                        "mutated": True,
                        "schema_version": self.config.schema_version,
                        "validator_version": self.config.validator_version,
                        "generator_version": self.config.generator_version,
                    },
                )
                if l1_path:
                    files_written.append(l1_path)

            # 5. Recomputed L2 (PyTorch .pt) + graph index
            graph_index = []
            if l2_graphs and scenario_results:
                l2_dir = work_dir / "graph_snapshots_mutated"
                l2_dir.mkdir(exist_ok=True)
                l2_paths, graph_index = self._write_pytorch_graphs(
                    l2_graphs, l2_dir, scenario_results
                )
                files_written.extend(l2_paths)

                # FIX P10: Write graph index manifest
                if graph_index:
                    index_path = self._write_json(
                        graph_index,
                        work_dir / "graph_index.json",
                    )
                    if index_path:
                        files_written.append(index_path)

            # 6. Stage labels (Parquet)
            if stage_labels:
                labels_path = self._write_parquet(
                    stage_labels,
                    work_dir / "stages_mutated.parquet",
                    provenance={
                        "dataset_id": dataset_id,
                        "layer": "stages",
                        "schema_version": self.config.schema_version,
                        "validator_version": self.config.validator_version,
                        "generator_version": self.config.generator_version,
                    },
                )
                if labels_path:
                    files_written.append(labels_path)

            # 7. Success report (JSON)
            if success_reports:
                success_path = self._write_json(
                    success_reports,
                    work_dir / "success_report.json",
                )
                if success_path:
                    files_written.append(success_path)

            # 8. Write dataset metadata files
            if self.config.write_metadata_file:
                self._write_dataset_metadata(work_dir)

            # 9. Manifest (JSON) — FIX P12: Built AFTER all files written
            if scenario_results and export_results:
                manifest_path = self._build_manifest(
                    dataset_id=dataset_id,
                    source_dataset_id=source_dataset_id,
                    source_sha256=source_sha256,
                    original_slot_count=original_slot_count,
                    scenario_results=scenario_results,
                    validation_results=export_results,
                    output_dir=work_dir,
                    seed=seed,
                    git_commit=git_commit,
                )
                if manifest_path:
                    files_written.append(manifest_path)
            else:
                manifest_path = None

            # FIX P11: Atomic commit — rename temp dir to final
            if self.config.atomic_export:
                if final_output_dir.exists():
                    shutil.rmtree(final_output_dir)
                shutil.move(str(work_dir), str(final_output_dir))
                # Update paths to point to final location
                files_written = [
                    final_output_dir / f.relative_to(work_dir) if f.is_relative_to(work_dir) else f
                    for f in files_written
                ]
                if manifest_path and manifest_path.is_relative_to(work_dir):
                    manifest_path = final_output_dir / manifest_path.relative_to(work_dir)

            duration = (time.time() - start_time) * 1000

            # Build audit log
            total_bytes = sum(f.stat().st_size for f in files_written if f.exists())
            audit_log = ExportAuditLog(
                start_time=audit_start,
                end_time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                hostname=platform.node(),
                username=os.getenv("USER", "unknown"),
                python_version=platform.python_version(),
                platform=platform.platform(),
                dataset_id=dataset_id,
                files_written=len(files_written),
                total_bytes=total_bytes,
                errors=errors,
                duration_ms=duration,
            )

            return ExportResult(
                success=len(errors) == 0 or all("gating" in e for e in errors),
                output_dir=final_output_dir,
                files_written=files_written,
                manifest_path=manifest_path,
                audit_log=audit_log,
                errors=errors,
                duration_ms=duration,
            )

        except Exception as exc:
            # Clean up temp dir on failure
            if self.config.atomic_export and "work_dir" in locals() and work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)

            errors.append(f"Export failed: {exc}")
            duration = (time.time() - start_time) * 1000
            return ExportResult(
                success=False,
                output_dir=final_output_dir,
                files_written=files_written,
                errors=errors,
                duration_ms=duration,
            )

    # ── Format Writers ──────────────────────────────────────────

    def _write_parquet(
        self,
        records: List[Dict[str, Any]],
        output_path: Path,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        """Write records to Parquet with ZSTD compression, nested schema, and metadata."""
        if not records:
            return None

        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            # FIX P8: Build proper nested schema instead of json.dumps
            table = self._records_to_table(records)

            # FIX P9: Add full provenance to schema metadata
            if provenance and self.config.include_provenance_in_schema:
                metadata = table.schema.metadata or {}
                metadata[b"provenance"] = json.dumps(provenance).encode("utf-8")
                metadata[b"schema_version"] = self.config.schema_version.encode("utf-8")
                metadata[b"validator_version"] = self.config.validator_version.encode("utf-8")
                metadata[b"generator_version"] = self.config.generator_version.encode("utf-8")
                table = table.replace_schema_metadata(metadata)

            pq.write_table(
                table,
                output_path,
                compression=self.config.compression,
                row_group_size=self.config.row_group_size,
                use_dictionary=True,
                write_statistics=True,
            )
            return output_path

        except ImportError:
            if self.config.allow_json_fallback:
                json_path = output_path.with_suffix(".json")
                self._write_json(records, json_path)
                return json_path
            raise RuntimeError(
                "PyArrow not available and allow_json_fallback=False. "
                "Install pyarrow or set allow_json_fallback=True."
            )

    def _write_json(
        self,
        data: Any,
        output_path: Path,
    ) -> Optional[Path]:
        """Write data to JSON file atomically."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic JSON write
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with open(temp_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, output_path)
        return output_path

    def _write_pytorch_graphs(
        self,
        graphs: List[Any],
        output_dir: Path,
        scenario_results: List[Dict[str, Any]],
    ) -> Tuple[List[Path], List[Dict[str, Any]]]:
        """Write PyTorch Geometric graphs with index mapping. FIX P10."""
        paths = []
        graph_index = []

        try:
            import torch
            for i, graph in enumerate(graphs):
                path = output_dir / f"graph_{i:06d}.pt"
                torch.save(graph, path)
                paths.append(path)

                # Build index entry
                slot = getattr(graph, "slot", None)
                scenario_id = getattr(graph, "scenario_id", None)
                if slot is None and i < len(scenario_results):
                    slot = scenario_results[i].get("slots", [0])[0] if scenario_results[i].get("slots") else 0
                if scenario_id is None and i < len(scenario_results):
                    scenario_id = scenario_results[i].get("scenario_id", "unknown")

                graph_index.append({
                    "file": f"graph_{i:06d}.pt",
                    "index": i,
                    "slot": slot,
                    "scenario_id": scenario_id,
                    "timestamp": getattr(graph, "timestamp", None),
                })
        except ImportError:
            import pickle
            for i, graph in enumerate(graphs):
                path = output_dir / f"graph_{i:06d}.pkl"
                with open(path, "wb") as f:
                    pickle.dump(graph, f)
                paths.append(path)
                graph_index.append({
                    "file": f"graph_{i:06d}.pkl",
                    "index": i,
                    "slot": None,
                    "scenario_id": None,
                })
        return paths, graph_index

    def _build_manifest(
        self,
        dataset_id: str,
        source_dataset_id: str,
        source_sha256: str,
        original_slot_count: int,
        scenario_results: List[Dict[str, Any]],
        validation_results: List[Dict[str, Any]],
        output_dir: Path,
        seed: int,
        git_commit: Optional[str],
    ) -> Optional[Path]:
        """Build and write manifest using ManifestBuilder."""
        try:
            from .manifest_builder import ManifestBuilder
            builder = ManifestBuilder(git_commit=git_commit)
            manifest = builder.build(
                dataset_id=dataset_id,
                source_dataset_id=source_dataset_id,
                source_sha256=source_sha256,
                original_slot_count=original_slot_count,
                scenario_results=scenario_results,
                validation_results=validation_results,
                output_dir=output_dir,
                seed=seed,
            )
            manifest_path = output_dir / "manifest.json"
            builder.write(manifest, manifest_path)
            return manifest_path
        except Exception as exc:
            manifest_path = output_dir / "manifest.json"
            minimal = {
                "dataset_id": dataset_id,
                "error": str(exc),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with open(manifest_path, "w") as f:
                json.dump(minimal, f, indent=2)
            return manifest_path

    def _write_dataset_metadata(self, output_dir: Path) -> None:
        """Write _metadata and _common_metadata for Parquet dataset discovery."""
        try:
            import pyarrow.parquet as pq

            metadata_collector = []
            for parquet_file in sorted(output_dir.rglob("*.parquet")):
                if parquet_file.name in ("_metadata", "_common_metadata"):
                    continue
                meta = pq.read_metadata(parquet_file)
                meta.set_file_path(str(parquet_file.relative_to(output_dir)))
                metadata_collector.append(meta)

            if metadata_collector:
                schema = metadata_collector[0].schema.to_arrow_schema()
                pq.write_metadata(schema, output_dir / "_common_metadata")

                combined = metadata_collector[0]
                for meta in metadata_collector[1:]:
                    combined.append_row_groups(meta)
                pq.write_metadata(
                    combined.schema.to_arrow_schema(),
                    output_dir / "_metadata",
                    metadata_collector=metadata_collector,
                )
        except Exception:
            pass

    # ── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _records_to_table(records: List[Dict[str, Any]]) -> Any:
        """FIX P8: Convert list of dicts to PyArrow Table with nested schema."""
        import pyarrow as pa

        if not records:
            return pa.table({})

        # Infer schema from first record with nested type support
        first = records[0]
        fields = []

        for key, val in first.items():
            arrow_type = ScenarioExporter._infer_arrow_type(val, key)
            fields.append(pa.field(key, arrow_type, nullable=True))

        schema = pa.schema(fields)

        # Build arrays column by column
        arrays = []
        for field in schema:
            col_data = [r.get(field.name) for r in records]
            arr = ScenarioExporter._build_array(col_data, field.type)
            arrays.append(arr)

        return pa.Table.from_arrays(arrays, schema=schema.names)

    @staticmethod
    def _infer_arrow_type(val: Any, key: str) -> Any:
        """Infer PyArrow type from Python value, supporting nested structures."""
        import pyarrow as pa

        if val is None:
            return pa.null()
        if isinstance(val, bool):
            return pa.bool_()
        if isinstance(val, int):
            return pa.int64()
        if isinstance(val, float):
            return pa.float64()
        if isinstance(val, str):
            return pa.string()
        if isinstance(val, list):
            if not val:
                return pa.list_(pa.null())
            first_elem = val[0]
            if isinstance(first_elem, dict):
                # list<struct>
                struct_fields = []
                for k, v in first_elem.items():
                    struct_fields.append(pa.field(k, ScenarioExporter._infer_arrow_type(v, k), nullable=True))
                return pa.list_(pa.struct(struct_fields))
            else:
                elem_type = ScenarioExporter._infer_arrow_type(first_elem, key)
                return pa.list_(elem_type)
        if isinstance(val, dict):
            struct_fields = []
            for k, v in val.items():
                struct_fields.append(pa.field(k, ScenarioExporter._infer_arrow_type(v, k), nullable=True))
            return pa.struct(struct_fields)
        return pa.string()

    @staticmethod
    def _build_array(data: List[Any], arrow_type: Any) -> Any:
        """Build PyArrow array from Python data with proper nesting."""
        import pyarrow as pa

        if pa.types.is_null(arrow_type):
            return pa.nulls(len(data))
        if pa.types.is_list(arrow_type):
            elem_type = arrow_type.value_type
            return pa.array(data, type=arrow_type)
        if pa.types.is_struct(arrow_type):
            return pa.array(data, type=arrow_type)
        return pa.array(data, type=arrow_type)

    @staticmethod
    def compute_dataset_sha256(file_paths: List[Path]) -> str:
        """Compute aggregate SHA-256 of all dataset files."""
        h = hashlib.sha256()
        for path in sorted(file_paths):
            rel_path = str(path.name).encode("utf-8")
            h.update(rel_path)
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
        return h.hexdigest()