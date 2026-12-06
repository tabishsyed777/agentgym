import pytest

from agentgym.agents.config import TransportConfig


@pytest.mark.parametrize("invalid", ["0", "-1", "nan", "inf", "invalid"])
def test_reject_invalid_timeout(monkeypatch: pytest.MonkeyPatch, invalid: str) -> None:
    monkeypatch.setenv("AGENTGYM_MODEL_TIMEOUT_SECONDS", invalid)
    with pytest.raises(ValueError):
        TransportConfig.resolve(None)


def test_explicit_timeout_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTGYM_MODEL_TIMEOUT_SECONDS", "2.5")
    assert TransportConfig.resolve(None).timeout_s == 2.5
    assert TransportConfig.resolve(1).timeout_s == 1
