#!/usr/bin/env python3
"""
Scenario Loader for ACL 2027 Research
Loads conflict scenarios from COLING data and prepares them for activation extraction
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Dict
import csv


@dataclass
class ConflictScenario:
    """Represents a single Theory of Mind conflict scenario"""

    stimulus_id: str
    story: str
    query: str

    # Candidate answers (four-way choice)
    queried_belief: str
    reality: str
    other_agent: str
    object_distractor: str

    # Metadata
    property_level: str  # L0, L1, L2, L3
    conflict_type: Optional[str] = None
    has_false_belief: Optional[bool] = None

    @property
    def candidates(self) -> Dict[str, str]:
        """Get all four candidates as dict"""
        return {
            "queried_belief": self.queried_belief,
            "reality": self.reality,
            "other_agent": self.other_agent,
            "object_distractor": self.object_distractor,
        }

    @property
    def prompt(self) -> str:
        """Construct full prompt with story + query"""
        return f"{self.story}\n\n{self.query}"


class ScenarioLoader:
    """Loads and manages Theory of Mind scenarios"""

    def __init__(self, data_source: str | Path):
        """
        Initialize loader with data source.

        Args:
            data_source: Path to CSV/JSONL file or directory containing scenarios
        """
        self.data_source = Path(data_source)
        self.scenarios: List[ConflictScenario] = []

    def load(self) -> List[ConflictScenario]:
        """Load scenarios from source"""
        if self.data_source.is_dir():
            self._load_from_directory()
        elif self.data_source.suffix == ".csv":
            self._load_from_csv()
        elif self.data_source.suffix == ".jsonl":
            self._load_from_jsonl()
        else:
            raise ValueError(f"Unknown format: {self.data_source}")

        print(f"✓ Loaded {len(self.scenarios)} scenarios")
        return self.scenarios

    def _load_from_directory(self):
        """Load from directory (search for CSV/JSONL files)"""
        csv_files = list(self.data_source.glob("**/*.csv"))
        jsonl_files = list(self.data_source.glob("**/*.jsonl"))

        if csv_files:
            for csv_file in csv_files:
                print(f"  Loading CSV: {csv_file.name}")
                self._load_from_csv(csv_file)
        elif jsonl_files:
            for jsonl_file in jsonl_files:
                print(f"  Loading JSONL: {jsonl_file.name}")
                self._load_from_jsonl(jsonl_file)
        else:
            raise FileNotFoundError(f"No CSV or JSONL files found in {self.data_source}")

    def _load_from_csv(self, path: Optional[Path] = None):
        """Load scenarios from CSV file"""
        path = path or self.data_source

        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                try:
                    scenario = ConflictScenario(
                        stimulus_id=row["stimulus_id"],
                        story=row.get("story", "") or row.get("prompt", ""),
                        query=row.get("query", "") or row.get("question", ""),
                        queried_belief=row.get("belief_answer", ""),
                        reality=row.get("reality_answer", ""),
                        other_agent=row.get("other_agent_answer", ""),
                        object_distractor=row.get("distractor_answer", "")
                        or row.get("object_distractor", ""),
                        property_level=row.get("property_level", "L3"),
                        conflict_type=row.get("conflict_type", None),
                        has_false_belief=row.get("has_false_belief", "").lower()
                        == "true"
                        if row.get("has_false_belief")
                        else None,
                    )
                    self.scenarios.append(scenario)
                except KeyError as e:
                    print(f"  Warning: Row missing {e}, skipping")

    def _load_from_jsonl(self, path: Optional[Path] = None):
        """Load scenarios from JSONL file"""
        path = path or self.data_source

        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                row = json.loads(line)

                try:
                    scenario = ConflictScenario(
                        stimulus_id=row["stimulus_id"],
                        story=row.get("story", "") or row.get("prompt", ""),
                        query=row.get("query", "") or row.get("question", ""),
                        queried_belief=row.get("belief_answer", ""),
                        reality=row.get("reality_answer", ""),
                        other_agent=row.get("other_agent_answer", ""),
                        object_distractor=row.get("distractor_answer", "")
                        or row.get("object_distractor", ""),
                        property_level=row.get("property_level", "L3"),
                        conflict_type=row.get("conflict_type", None),
                    )
                    self.scenarios.append(scenario)
                except KeyError as e:
                    print(f"  Warning: Row missing {e}, skipping")

    def filter_by_property(self, property_level: str) -> List[ConflictScenario]:
        """Filter scenarios by property level (L1, L2, L3, etc.)"""
        return [s for s in self.scenarios if s.property_level == property_level]

    def filter_by_conflict_type(self, conflict_type: str) -> List[ConflictScenario]:
        """Filter scenarios by conflict type"""
        return [s for s in self.scenarios if s.conflict_type == conflict_type]

    def sample(self, n: int) -> List[ConflictScenario]:
        """Random sample of n scenarios"""
        import random

        return random.sample(self.scenarios, min(n, len(self.scenarios)))

    def head(self, n: int) -> List[ConflictScenario]:
        """First n scenarios"""
        return self.scenarios[:n]

    def __len__(self) -> int:
        return len(self.scenarios)

    def __getitem__(self, idx: int) -> ConflictScenario:
        return self.scenarios[idx]


class ScenariosWithProperties:
    """Associates scenarios with their induced properties"""

    def __init__(self, scenarios: List[ConflictScenario]):
        self.scenarios = scenarios

    def get_with_properties(
        self, scenario: ConflictScenario, properties: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Annotate scenario with property values"""
        return {
            "stimulus_id": scenario.stimulus_id,
            "prompt": scenario.prompt,
            "candidates": scenario.candidates,
            "properties": properties,
        }

    def save_with_properties(
        self,
        output_path: str | Path,
        properties_map: Dict[str, Dict[str, Any]],
    ):
        """
        Save scenarios annotated with induced properties.

        Args:
            output_path: Where to save (JSONL format)
            properties_map: Dict mapping stimulus_id → properties dict
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            for scenario in self.scenarios:
                props = properties_map.get(scenario.stimulus_id, {})
                annotated = self.get_with_properties(scenario, props)
                f.write(json.dumps(annotated) + "\n")

        print(f"✓ Saved {len(self.scenarios)} scenario-property pairs to {output_path}")
