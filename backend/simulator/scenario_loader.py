"""
Loader and typed Pydantic models for versioned YAML attacker scenario specs.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional
import yaml
from pydantic import BaseModel, Field


SCENARIOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenarios")
PolicyType = Literal["scripted", "random_parameter", "bandit"]
AdaptationAction = Literal["retry", "slow_down", "split_smaller", "switch_route", "drop_mule", "abort"]


class ScenarioParams(BaseModel):
    chain_length: int = Field(default=4, ge=2, le=12)
    hop_delay_sec: int = Field(default=60, ge=1, le=86400)
    split_pattern: str = Field(default="serial")
    amount: int = Field(default=50000, gt=0)
    num_mules: int = Field(default=3, ge=1, le=20)
    banks_used: List[str] = Field(default_factory=lambda: ["SBI", "AXIS", "IOB"])
    channels: List[str] = Field(default_factory=lambda: ["IMPS", "UPI"])
    max_adaptations: int = Field(default=5, ge=1, le=20)
    recruit_dormant_or_new: bool = False
    new_device_spoof: bool = False


class ScenarioDefinition(BaseModel):
    scenario_id: str
    version: str
    name: str
    description: str
    pattern_type: str
    default_params: ScenarioParams
    adaptation_options: List[AdaptationAction]


def load_all_scenarios(scenarios_dir: str = SCENARIOS_DIR) -> Dict[str, ScenarioDefinition]:
    scenarios: Dict[str, ScenarioDefinition] = {}
    if not os.path.isdir(scenarios_dir):
        return scenarios
    for fname in sorted(os.listdir(scenarios_dir)):
        if not fname.endswith((".yaml", ".yml")):
            continue
        with open(os.path.join(scenarios_dir, fname), "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        spec = ScenarioDefinition(**raw)
        scenarios[spec.scenario_id] = spec
    return scenarios


def get_scenario(scenario_id: str, scenarios_dir: str = SCENARIOS_DIR) -> ScenarioDefinition:
    catalog = load_all_scenarios(scenarios_dir)
    if scenario_id not in catalog:
        raise ValueError(f"Unknown scenario_id '{scenario_id}'. Available: {list(catalog.keys())}")
    return catalog[scenario_id]
