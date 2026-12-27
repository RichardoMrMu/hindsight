"""Unit tests for per-bank and per-strategy consolidation_dedup_threshold (#7916).

Verifies:
  * ``consolidation_dedup_threshold`` is hierarchical (per-bank configurable &
    exportable via ``BankTemplateConfig``) without leaking into credentials;
  * ``ConfigResolver`` resolves per-bank overrides independently and rejects
    booleans, non-finite floats, and values outside ``[0.0, 1.0]``;
  * ``consolidation_strategies`` may override ``consolidation_dedup_threshold``
    per scope (first-strategy-wins, active in preview, strict validation on
    write, defensive parsing at runtime, honoured by ``_config_for_scope`` and
    ``_dedup_active``).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from hindsight_api.api.http import _bank_template_config_from_overrides
from hindsight_api.config import HindsightConfig
from hindsight_api.config_resolver import ConfigResolver, _validate_consolidation_strategies
from hindsight_api.engine.bank_templates import BankTemplateConfig
from hindsight_api.engine.consolidation.consolidator import (
    _config_for_scope,
    _dedup_active,
    _parse_consolidation_strategies,
    preview_consolidation_strategies,
)
from hindsight_api.engine.response_models import StrictConsolidationStrategySpec


class _InMemoryConfigBackend:
    """Minimal DatabaseBackend stand-in for ConfigResolver per-bank tests."""

    def __init__(self) -> None:
        self.configs: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def acquire(self):
        yield _InMemoryConfigConn(self.configs)

    @asynccontextmanager
    async def transaction(self):
        yield _InMemoryConfigConn(self.configs)


class _InMemoryConfigConn:
    def __init__(self, configs: dict[str, dict[str, Any]]) -> None:
        self._configs = configs

    async def fetchrow(self, sql: str, bank_id: str, *_args: Any):
        return {"config": dict(self._configs.get(bank_id, {}))}

    async def execute(self, sql: str, *args: Any) -> None:
        if "SET config =" in sql:
            import json

            raw_json, bank_id = args[0], args[1]
            updates = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
            merged = dict(self._configs.get(bank_id, {}))
            merged.update(updates)
            self._configs[bank_id] = merged


def _resolver() -> ConfigResolver:
    return ConfigResolver(backend=_InMemoryConfigBackend())


def _scope_config(strategies, *, dedup_threshold: float = 0.97, mission: str = "Bank mission"):
    return SimpleNamespace(
        consolidation_strategies=strategies,
        observation_scope_limits=None,
        observations_mission=mission,
        max_observations_per_scope=-1,
        consolidation_source_facts_max_tokens=4096,
        consolidation_source_facts_max_tokens_per_observation=256,
        consolidation_dedup_threshold=dedup_threshold,
    )


def test_consolidation_dedup_threshold_is_configurable_and_exportable():
    configurable = HindsightConfig.get_configurable_fields()
    assert "consolidation_dedup_threshold" in configurable
    assert "consolidation_dedup_threshold" not in HindsightConfig.get_credential_fields()
    assert "consolidation_dedup_threshold" in BankTemplateConfig.model_fields


@pytest.mark.asyncio
async def test_per_bank_consolidation_dedup_threshold_resolves_independently():
    resolver = _resolver()

    await resolver.update_bank_config("high-churn-bank", {"consolidation_dedup_threshold": 0.92})
    await resolver.update_bank_config("disabled-bank", {"consolidation_dedup_threshold": 1})

    high_churn = await resolver.resolve_full_config("high-churn-bank")
    disabled = await resolver.resolve_full_config("disabled-bank")
    untouched = await resolver.resolve_full_config("sparse-bank")

    assert high_churn.consolidation_dedup_threshold == pytest.approx(0.92)
    assert _dedup_active(high_churn) is True
    assert disabled.consolidation_dedup_threshold == pytest.approx(1.0)
    assert _dedup_active(disabled) is False
    assert untouched.consolidation_dedup_threshold == pytest.approx(0.97)

    # Clearing via None reverts to server default.
    await resolver.update_bank_config("high-churn-bank", {"consolidation_dedup_threshold": None})
    reverted = await resolver.resolve_full_config("high-churn-bank")
    assert reverted.consolidation_dedup_threshold == pytest.approx(0.97)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", [-0.01, 1.01, 92, float("nan"), float("inf"), True, False, "0.92"])
async def test_per_bank_consolidation_dedup_threshold_rejects_invalid_values(bad_value: Any):
    resolver = _resolver()
    with pytest.raises(ValueError, match="consolidation_dedup_threshold"):
        await resolver.update_bank_config("bank-a", {"consolidation_dedup_threshold": bad_value})


def test_bank_template_config_accepts_valid_and_rejects_invalid_dedup_threshold():
    exported = _bank_template_config_from_overrides({"consolidation_dedup_threshold": 0.92})
    assert exported is not None
    assert exported.consolidation_dedup_threshold == pytest.approx(0.92)

    assert BankTemplateConfig(consolidation_dedup_threshold=1).consolidation_dedup_threshold == pytest.approx(1.0)
    assert BankTemplateConfig(consolidation_dedup_threshold=0).consolidation_dedup_threshold == pytest.approx(0.0)

    for bad in (-0.1, 1.05, float("nan"), float("inf"), True, False, "0.92"):
        with pytest.raises(ValidationError):
            BankTemplateConfig(consolidation_dedup_threshold=bad)  # type: ignore[arg-type]


def test_strategy_overrides_consolidation_dedup_threshold_per_scope():
    strategies = [
        {"scopes": [{"tags": ["agent:*"]}], "consolidation_dedup_threshold": 0.92},
        {"scopes": [{"tags": ["scratch:*"]}], "consolidation_dedup_threshold": 1},
    ]
    config = _scope_config(strategies, dedup_threshold=0.97)

    agent_cfg = _config_for_scope(config, ["agent:codex"])
    scratch_cfg = _config_for_scope(config, ["scratch:tmp"])
    default_cfg = _config_for_scope(config, ["user:dana"])

    assert agent_cfg.consolidation_dedup_threshold == pytest.approx(0.92)
    assert _dedup_active(agent_cfg) is True
    assert scratch_cfg.consolidation_dedup_threshold == pytest.approx(1.0)
    assert _dedup_active(scratch_cfg) is False
    assert default_cfg.consolidation_dedup_threshold == pytest.approx(0.97)

    preview = preview_consolidation_strategies(
        strategies,
        [(["agent:codex"], 12), (["scratch:tmp"], 4), (["user:dana"], 8)],
        sample_limit=5,
        complete=True,
    )
    assert preview.strategies[0].active is True
    assert preview.strategies[0].claimed_count == 1
    assert preview.strategies[1].active is True
    assert preview.strategies[1].claimed_count == 1


def test_first_claiming_strategy_wins_whole_for_dedup_threshold():
    """An earlier claiming strategy that omits consolidation_dedup_threshold keeps
    the bank-wide threshold rather than falling through to a later strategy."""
    strategies = [
        {"scopes": [{"tags": ["agent:*"]}], "observations_mission": "Agent brief."},
        {"scopes": [{"tags": ["agent:codex"]}], "consolidation_dedup_threshold": 0.90},
    ]
    config = _scope_config(strategies, dedup_threshold=0.97)

    resolved = _config_for_scope(config, ["agent:codex"])
    assert resolved.observations_mission == "Agent brief."
    assert resolved.consolidation_dedup_threshold == pytest.approx(0.97)


@pytest.mark.parametrize("bad_value", [-0.01, 1.01, float("nan"), float("inf"), True, False, "0.92"])
def test_strategy_dedup_threshold_validation_and_defensive_parsing(bad_value: Any):
    # Write-side strict validation rejects invalid values.
    entry = {"scopes": [{"tags": ["agent:*"]}], "consolidation_dedup_threshold": bad_value}
    with pytest.raises(ValidationError):
        StrictConsolidationStrategySpec.model_validate(entry)
    with pytest.raises(ValueError, match="consolidation_dedup_threshold"):
        _validate_consolidation_strategies([entry])

    # Runtime defensive parser skips an entry whose only override is invalid,
    # and keeps valid sibling overrides when only the dedup threshold is invalid.
    assert _parse_consolidation_strategies([entry]) == []
    mixed = {
        "scopes": [{"tags": ["agent:*"]}],
        "observations_mission": "Keep good mission.",
        "consolidation_dedup_threshold": bad_value,
    }
    parsed = _parse_consolidation_strategies([mixed])
    assert len(parsed) == 1
    assert parsed[0].observations_mission == "Keep good mission."
    assert parsed[0].consolidation_dedup_threshold is None
