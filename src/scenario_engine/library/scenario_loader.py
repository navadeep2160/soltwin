"""
scenario_loader.py — Production-Grade Scenario Configuration Loader

Implements 3-layer template resolution:
  Layer 1: base_scenario.yaml (defaults)
  Layer 2: scenario-specific YAML (overrides)
  Layer 3: research/*.yaml (report metadata only)

v1.3.2 — FIXED:
  - __init__ now properly converts config_dir to Path object
  - _interpolate_severity_vars() now actually interpolates placeholders
  - validate() checks operation names against execution layer
  - validate() checks family names against known families
  - _resolve() handles missing documentation key safely
  - load_research() validates required keys
  - Added resolve_for_severity() for execution layer consumption
"""

from __future__ import annotations

import copy
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Callable

import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ScenarioLoadError(Exception):
    """Base exception for scenario loading errors."""
    pass


class ScenarioFileNotFoundError(ScenarioLoadError):
    """Raised when a scenario YAML file does not exist."""
    pass


class ScenarioParseError(ScenarioLoadError):
    """Raised when YAML parsing fails."""
    pass


class ScenarioDirectoryError(ScenarioLoadError):
    """Raised when a scenario directory is invalid."""
    pass


# ---------------------------------------------------------------------------
# ScenarioLoader
# ---------------------------------------------------------------------------

class ScenarioLoader:
    """Load and resolve scenario configurations with template inheritance.

    Combines pure YAML parsing with template resolution, validation,
    and severity interpolation for execution layer consumption.
    """

    VERSION = "1.3.2"

    # Known families from execution layer catalog
    KNOWN_FAMILIES = {
        "slot_production",
        "consensus_behavior",
        "consensus_structure",
        "validator_health",
        "validator_failure",
        "fork_persistence",
        "transaction_pressure",
    }

    # Known operation names from execution layer OPERATION_REGISTRY
    # These MUST stay in sync with execution/protocol_operations.py
    KNOWN_OPERATIONS = {
        "VoteLatencyShift",
        "LeaderFailure",
        "SmallValidatorShutdown",
        "MassValidatorDropout",
        "VoteSplit",
        "TransactionSurge",
        "VoteLatencyIncrease",
    }

    def __init__(
        self,
        config_dir: Optional[Path] = None,
        base_file: str = "base_scenario.yaml",
        profiles_file: str = "severity_profiles.yaml",
    ) -> None:
        # FIXED: Ensure config_dir is a Path object, not a string
        self.config_dir = Path(config_dir) if config_dir else Path("config/scenarios")
        self.base_file = self.config_dir / base_file
        self.profiles_file = self.config_dir / profiles_file
        self.research_dir = self.config_dir / "research"

        # Cache loaded templates
        self._base: Optional[Dict[str, Any]] = None
        self._profiles: Optional[Dict[str, Any]] = None
        self._research_cache: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Pure YAML Loading (no business logic)
    # ------------------------------------------------------------------

    def load_raw(self, path: Path) -> Dict[str, Any]:
        """Load a single YAML file. Pure parser — no metadata injection."""
        path = Path(path)
        if not path.exists():
            raise ScenarioFileNotFoundError(f"File not found: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ScenarioParseError(f"YAML parse error in {path}: {e}")
        except UnicodeDecodeError as e:
            raise ScenarioParseError(f"Encoding error in {path}: {e}")
        except OSError as e:
            raise ScenarioLoadError(f"Error reading {path}: {e}")

        return data if data is not None else {}

    def load_all_raw(
        self,
        directory: Path,
        *,
        fail_fast: bool = False,
        on_error: Optional[Callable[[Path, ScenarioLoadError], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Load all YAML files in a directory. Pure parser."""
        directory = Path(directory)
        if not directory.exists():
            raise ScenarioDirectoryError(f"Directory not found: {directory}")
        if not directory.is_dir():
            raise ScenarioDirectoryError(f"Not a directory: {directory}")

        configs: Dict[str, Dict[str, Any]] = {}
        yaml_files = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))

        for yaml_file in yaml_files:
            try:
                config = self.load_raw(yaml_file)
                stem = yaml_file.stem
                if stem in configs:
                    msg = f"Duplicate scenario stem '{stem}' — overwriting with {yaml_file}"
                    logger.warning(msg)
                    if fail_fast:
                        raise ScenarioLoadError(msg)
                configs[stem] = config
            except ScenarioLoadError as e:
                if fail_fast:
                    raise
                if on_error:
                    on_error(yaml_file, e)
                logger.warning(f"Skipping {yaml_file}: {e}")

        logger.info(f"Loaded {len(configs)} scenario configs from {directory}")
        return configs

    # ------------------------------------------------------------------
    # Template Resolution (business logic)
    # ------------------------------------------------------------------

    def load(self, scenario_id: str) -> Dict[str, Any]:
        """Load fully resolved scenario configuration (templates merged)."""
        base = self._load_base()
        profiles = self._load_profiles()

        scenario_path = self.config_dir / f"{scenario_id}.yaml"
        if not scenario_path.exists():
            raise ScenarioLoadError(f"Scenario not found: {scenario_path}")

        scenario = self.load_raw(scenario_path)
        resolved = self._resolve(base, profiles, scenario)
        return resolved

    def load_research(self, scenario_id: str) -> Optional[Dict[str, Any]]:
        """Load research metadata (separate from execution config)."""
        if scenario_id in self._research_cache:
            return self._research_cache[scenario_id]

        research_path = self.research_dir / f"{scenario_id}_research.yaml"
        if not research_path.exists():
            return None

        research = self.load_raw(research_path)

        # FIXED: Validate minimal required keys
        required_keys = ["scenario_id", "research_version", "incidents"]
        for key in required_keys:
            if key not in research:
                raise ScenarioLoadError(
                    f"Research file {research_path} missing required key: {key}"
                )

        self._research_cache[scenario_id] = research
        return research

    def list_scenarios(self) -> List[str]:
        """List all available scenario IDs."""
        scenarios = []
        for f in self.config_dir.glob("*.yaml"):
            if f.name not in ("base_scenario.yaml", "severity_profiles.yaml"):
                scenarios.append(f.stem)
        return sorted(scenarios)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, scenario_id: str) -> Tuple[bool, List[str]]:
        """Validate scenario configuration completeness."""
        errors: List[str] = []

        try:
            config = self.load(scenario_id)
        except ScenarioLoadError as e:
            return False, [str(e)]

        # Required top-level keys
        required = ["scenario_id", "family", "version", "protocol_operations", "severity_profiles"]
        for key in required:
            if key not in config:
                errors.append(f"Missing required key: {key}")

        # FIXED: Validate family against known families
        family = config.get("family")
        if family and family not in self.KNOWN_FAMILIES:
            families = sorted(self.KNOWN_FAMILIES)
            errors.append(f"Unknown family '{family}'. Known families: {families}")

        # Validate severity profiles
        if "severity_profiles" in config:
            for severity in ("mild", "moderate", "severe"):
                if severity not in config["severity_profiles"]:
                    errors.append(f"Missing severity profile: {severity}")

        # Validate protocol operations
        if "protocol_operations" in config:
            for i, op in enumerate(config["protocol_operations"]):
                for key in ("name", "target", "params"):
                    if key not in op:
                        errors.append(f"Operation {i} missing: {key}")
                # FIXED: Validate operation name against execution layer
                op_name = op.get("name", "")
                if op_name and op_name not in self.KNOWN_OPERATIONS:
                    ops = sorted(self.KNOWN_OPERATIONS)
                    errors.append(f"Operation {i} has unknown name '{op_name}'. Known: {ops}")

        # Validate invariants
        if "invariants" in config:
            for key in ("must_change", "must_not_change"):
                if key not in config["invariants"]:
                    errors.append(f"Missing invariants.{key}")

        return len(errors) == 0, errors

    # ------------------------------------------------------------------
    # Severity Resolution for Execution Layer
    # ------------------------------------------------------------------

    def resolve_for_severity(
        self,
        scenario_id: str,
        severity: str = "moderate",
    ) -> Dict[str, Any]:
        """Load scenario and fully interpolate for a specific severity level."""
        config = self.load(scenario_id)

        if "severity_profiles" not in config:
            raise ScenarioLoadError(f"No severity_profiles found for {scenario_id}")

        if severity not in config["severity_profiles"]:
            available = list(config["severity_profiles"].keys())
            raise ScenarioLoadError(
                f"Unknown severity '{severity}' for {scenario_id}. Available: {available}"
            )

        resolved = copy.deepcopy(config)
        severity_profile = resolved["severity_profiles"][severity]

        # FIXED: Actually interpolate placeholders
        resolved["protocol_operations"] = self._interpolate_severity_vars(
            resolved.get("protocol_operations", []),
            severity_profile,
        )

        # Also interpolate any ${severity.X} in other string fields
        resolved = self._deep_interpolate(resolved, severity_profile)

        # Add metadata about which severity was selected
        resolved["_resolved_severity"] = severity
        resolved["_resolved_params"] = severity_profile.get("params", {})

        return resolved

    # ------------------------------------------------------------------
    # Resolution Engine (private)
    # ------------------------------------------------------------------

    def _resolve(
        self,
        base: Dict[str, Any],
        profiles: Dict[str, Any],
        scenario: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Resolve template inheritance: base + profiles + scenario."""
        resolved = copy.deepcopy(base)

        # 1. Resolve temporal_profile template
        if "temporal_profile" in scenario:
            tp = scenario["temporal_profile"]
            if "template" in tp:
                template_name = tp["template"]
                template = self._get_temporal_template(profiles, template_name)
                resolved["temporal_profile"] = copy.deepcopy(template)
                if "custom_phases" in tp:
                    resolved["temporal_profile"]["phases"] = tp["custom_phases"]
                if "phases" in tp and "custom_phases" not in tp:
                    resolved["temporal_profile"]["phases"] = tp["phases"]
            else:
                resolved["temporal_profile"] = tp

        # 2. Resolve physics_constraints template
        if "physics_constraints" in scenario:
            pc = scenario["physics_constraints"]
            if "template" in pc:
                template_name = pc["template"]
                template = self._get_physics_template(profiles, template_name)
                resolved["physics_constraints"] = copy.deepcopy(template)
                if "additional_rules" in pc:
                    resolved["physics_constraints"]["rules"].extend(pc["additional_rules"])
            else:
                resolved["physics_constraints"] = pc

        # 3. Resolve success_criteria template
        if "success_criteria" in scenario:
            sc = scenario["success_criteria"]
            if "template" in sc:
                template_name = sc["template"]
                template = self._get_success_template(profiles, template_name)
                resolved["success_criteria"] = copy.deepcopy(template)
                for key in ("primary_feature", "expected_direction", "min_relative_change", "secondary_features"):
                    if key in sc:
                        resolved["success_criteria"][key] = sc[key]
            else:
                resolved["success_criteria"] = sc

        # 4. Resolve documentation base_limitations
        # FIXED: Ensure documentation key exists before merging
        if "documentation" in scenario:
            doc = scenario["documentation"]
            if "documentation" not in resolved:
                resolved["documentation"] = {}
            if "specific_limitations" in doc:
                base_limits = resolved.get("documentation", {}).get("base_limitations", [])
                resolved["documentation"]["limitations"] = base_limits + doc["specific_limitations"]
            if "honest_label" in doc:
                resolved["documentation"]["honest_label"] = doc["honest_label"]
            if "confidence" in doc:
                resolved["documentation"]["confidence"] = doc["confidence"]

        # 5. Merge scenario-specific overrides (highest priority)
        for key in ("scenario_id", "family", "version", "supports_composition",
                    "description", "motivation", "requires", "invariants",
                    "protocol_operations", "severity_profiles"):
            if key in scenario:
                resolved[key] = scenario[key]

        # 6. Validate severity placeholders exist (do not interpolate yet)
        resolved["protocol_operations"] = self._validate_severity_placeholders(
            resolved.get("protocol_operations", []),
            resolved.get("severity_profiles", {}),
        )

        return resolved

    def _validate_severity_placeholders(
        self,
        operations: List[Dict[str, Any]],
        severity_profiles: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Validate that all ${severity.X} placeholders reference valid keys."""
        if not severity_profiles:
            return operations

        valid_keys = set()
        for profile in severity_profiles.values():
            if isinstance(profile, dict) and "params" in profile:
                valid_keys.update(profile["params"].keys())

        placeholder_pattern = re.compile(r"\$\{severity\.([^}]+)\}")

        for op in operations:
            params = op.get("params", {})
            for key, value in params.items():
                if isinstance(value, str):
                    matches = placeholder_pattern.findall(value)
                    for match in matches:
                        if match not in valid_keys:
                            placeholder = "${severity." + match + "}"
                            op_name = op.get("name", "unknown")
                            raise ScenarioLoadError(
                                f"Unknown severity placeholder: {placeholder} "
                                f"in operation '{op_name}'. "
                                f"Valid keys: {sorted(valid_keys)}"
                            )

        return operations

    def _interpolate_severity_vars(
        self,
        operations: List[Dict[str, Any]],
        severity_profile: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """FIXED: Actually replace ${severity.X} placeholders with values."""
        if not operations:
            return operations

        params = severity_profile.get("params", {}) if isinstance(severity_profile, dict) else {}
        placeholder_pattern = re.compile(r"\$\{severity\.([^}]+)\}")

        interpolated = copy.deepcopy(operations)
        for op in interpolated:
            op_params = op.get("params", {})
            for key, value in op_params.items():
                if isinstance(value, str):
                    match = placeholder_pattern.match(value)
                    if match:
                        severity_key = match.group(1)
                        if severity_key in params:
                            op_params[key] = params[severity_key]
                        else:
                            placeholder = "${severity." + severity_key + "}"
                            raise ScenarioLoadError(
                                f"Cannot interpolate {placeholder}: "
                                f"not found in severity profile params. "
                                f"Available: {list(params.keys())}"
                            )

        return interpolated

    def _deep_interpolate(
        self,
        obj: Any,
        severity_profile: Dict[str, Any],
    ) -> Any:
        """Recursively interpolate ${severity.X} placeholders in nested structures."""
        params = severity_profile.get("params", {}) if isinstance(severity_profile, dict) else {}
        placeholder_pattern = re.compile(r"\$\{severity\.([^}]+)\}")

        if isinstance(obj, dict):
            return {k: self._deep_interpolate(v, severity_profile) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._deep_interpolate(item, severity_profile) for item in obj]
        elif isinstance(obj, str):
            match = placeholder_pattern.match(obj)
            if match:
                severity_key = match.group(1)
                return params.get(severity_key, obj)
            return obj
        else:
            return obj

    def _get_temporal_template(self, profiles: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Retrieve temporal phase template by name."""
        templates = profiles.get("temporal_templates", {})
        if name not in templates:
            raise ScenarioLoadError(f"Unknown temporal template: {name}")
        return templates[name]

    def _get_physics_template(self, profiles: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Retrieve physics constraint template by name."""
        templates = profiles.get("physics_templates", {})
        if name not in templates:
            raise ScenarioLoadError(f"Unknown physics template: {name}")
        template = copy.deepcopy(templates[name])

        if "extends" in template:
            parent_name = template.pop("extends")
            parent = self._get_physics_template(profiles, parent_name)
            merged = copy.deepcopy(parent)
            if "rules" in template:
                merged["rules"] = merged.get("rules", []) + template["rules"]
            return merged

        return template

    def _get_success_template(self, profiles: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Retrieve success criteria template by name."""
        templates = profiles.get("success_templates", {})
        if name not in templates:
            raise ScenarioLoadError(f"Unknown success template: {name}")
        return templates[name]

    # ------------------------------------------------------------------
    # Loading (private)
    # ------------------------------------------------------------------

    def _load_base(self) -> Dict[str, Any]:
        """Load base scenario template."""
        if self._base is not None:
            return self._base

        if not self.base_file.exists():
            raise ScenarioLoadError(f"Base template not found: {self.base_file}")

        self._base = self.load_raw(self.base_file)
        return self._base

    def _load_profiles(self) -> Dict[str, Any]:
        """Load severity profiles and templates."""
        if self._profiles is not None:
            return self._profiles

        if not self.profiles_file.exists():
            raise ScenarioLoadError(f"Profiles not found: {self.profiles_file}")

        self._profiles = self.load_raw(self.profiles_file)
        return self._profiles


# ---------------------------------------------------------------------------
# Backward-compatible aliases for library/__init__.py imports
# ---------------------------------------------------------------------------

ScenarioLoaderError = ScenarioLoadError
"""Backward-compatible alias for imports from library/__init__.py."""

ScenarioFileNotFoundError = ScenarioLoadError
"""Backward-compatible alias — raised when file not found."""

ScenarioParseError = ScenarioLoadError  
"""Backward-compatible alias — raised when YAML parsing fails."""

ScenarioDirectoryError = ScenarioLoadError
"""Backward-compatible alias — raised when directory invalid."""