"""Offline tests for app/core/typesafe_client.py: which route Jev is reached
by, which pinned model that route is asked for, and what a call records.

typesafe_sdk.TypeSafeClient is replaced by a fake, so nothing here touches
the network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import typesafe_sdk

from app.core import typesafe_client
from app.core.job_stats import JobStats


def _settings(typesafe_key: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(typesafe_key=typesafe_key, openrouter_api_key="or-key")


class _FakeClient:
    """Records how it was built and what it was asked; answers one Choice."""

    instances: list[_FakeClient] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls: list[dict] = []
        _FakeClient.instances.append(self)

    def system_one(self, *, state, questions, model):
        self.calls.append({"state": state, "questions": questions, "model": model})
        answer = SimpleNamespace(
            choice="supports", confidence=0.9,
            probabilities={"supports": 0.9, "contradicts": 0.05, "says_nothing": 0.05},
        )
        return SimpleNamespace(
            model=model,
            usage=SimpleNamespace(input_tokens=438, output_tokens=44),
            answers={"answer": answer},
        )


@pytest.fixture
def fake_sdk(monkeypatch):
    _FakeClient.instances = []
    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", _FakeClient)
    # The client is a process-wide singleton; each test builds its own.
    monkeypatch.setattr(typesafe_client, "_client", None)
    return _FakeClient


def _ask(settings, job_stats=None):
    return typesafe_client.ask_choice(
        settings=settings, state={"claim": "c"}, instructions="i",
        criteria={"supports": None, "contradicts": None, "says_nothing": None},
        purpose="claim_verification", job_stats=job_stats,
    )


# ── route selection ─────────────────────────────────────────────


def test_without_a_typesafe_key_jev_goes_through_openrouter(fake_sdk):
    _ask(_settings())
    (client,) = fake_sdk.instances
    assert client.kwargs == {"api_key": "or-key", "base_url": "https://openrouter.ai/api"}


def test_a_typesafe_key_selects_the_native_api(fake_sdk):
    _ask(_settings(typesafe_key="ts-key"))
    (client,) = fake_sdk.instances
    assert client.kwargs == {"api_key": "ts-key"}


def test_an_empty_typesafe_key_counts_as_unset():
    # `TYPESAFE_KEY=` in .env, as .env.example ships it, arrives as "".
    assert typesafe_client.uses_openrouter(_settings(typesafe_key=""))


# ── the pinned model, per route ─────────────────────────────────


def test_each_route_is_asked_for_its_own_name_of_the_pinned_release(fake_sdk):
    _ask(_settings())
    _ask(_settings())  # singleton: same client, second call
    assert [c["model"] for c in fake_sdk.instances[0].calls] == [
        typesafe_client.OPENROUTER_MODEL, typesafe_client.OPENROUTER_MODEL,
    ]
    assert typesafe_client.model_for(_settings(typesafe_key="k")) == typesafe_client.NATIVE_MODEL


def test_neither_route_floats_on_an_alias():
    # A `-latest` or undated alias would move under the thresholds measured
    # against this release without the code changing.
    assert "latest" not in typesafe_client.NATIVE_MODEL
    assert "latest" not in typesafe_client.OPENROUTER_MODEL
    assert typesafe_client.OPENROUTER_MODEL.rsplit("-", 1)[-1].isdigit()


def test_an_explicit_model_overrides_the_route_default(fake_sdk):
    typesafe_client.ask_choice(
        settings=_settings(), state={}, instructions="i", criteria={"a": None},
        model="typesafe/jev-1.14",
    )
    assert fake_sdk.instances[0].calls[0]["model"] == "typesafe/jev-1.14"


# ── answers and accounting ──────────────────────────────────────


def test_choice_answer_carries_the_distribution(fake_sdk):
    answer = _ask(_settings())
    assert answer.choice == "supports"
    assert answer.probabilities["contradicts"] == 0.05


@pytest.mark.parametrize("typesafe_key, expected_model", [
    (None, typesafe_client.OPENROUTER_MODEL),
    ("ts-key", f"typesafe/{typesafe_client.NATIVE_MODEL}"),
])
def test_the_recorded_model_has_one_typesafe_prefix(fake_sdk, typesafe_key, expected_model):
    stats = JobStats()
    _ask(_settings(typesafe_key=typesafe_key), job_stats=stats)
    (record,) = stats._llm_calls
    assert record.model == expected_model
    assert record.purpose == "claim_verification"
    assert (record.input_tokens, record.output_tokens) == (438, 44)
