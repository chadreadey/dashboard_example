import urllib.request
from types import SimpleNamespace

import openai
import pytest

from ask import llm
from ask.llm import GRAMMAR, classify
from ask.spec import METRICS


def _server_up() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=1.0) as r:
            return r.status == 200
    except OSError:
        return False


def _fake(monkeypatch, content=None, error=None):
    captured = {}

    def create(self, **kwargs):
        captured.update(kwargs)
        if error is not None:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", create)
    return captured


def test_returns_metric_from_server(monkeypatch):
    _fake(monkeypatch, "revenue")
    assert classify("what do we keep") == "revenue"


def test_strips_think_block(monkeypatch):
    _fake(monkeypatch, "<think>\n\n</think>\n\npipeline")
    assert classify("x") == "pipeline"


def test_unsupported_is_returned(monkeypatch):
    _fake(monkeypatch, "unsupported")
    assert classify("why did it drop") == "unsupported"


def test_out_of_list_is_none(monkeypatch):
    _fake(monkeypatch, "banana")
    assert classify("x") is None


def test_server_down_is_none(monkeypatch):
    _fake(
        monkeypatch,
        error=openai.APIConnectionError(
            request=SimpleNamespace(headers={}, method="POST", url="http://127.0.0.1:8080")
        ),
    )
    assert classify("x") is None


def test_sends_grammar_and_no_think(monkeypatch):
    got = _fake(monkeypatch, "premium")
    classify("how much did we write")
    assert got["extra_body"]["grammar"] == GRAMMAR
    assert got["messages"][-1]["role"] == "user"
    assert got["messages"][-1]["content"].endswith(" /no_think")
    assert got["temperature"] == 0 and got["max_tokens"] == 10 and got["model"] == "local"


def test_grammar_lists_every_metric():
    for m in (*METRICS, "unsupported"):
        assert f'"{m}"' in GRAMMAR


def test_client_is_local_only():
    assert llm.DEFAULT_BASE_URL.startswith("http://127.0.0.1")


@pytest.mark.skipif(not _server_up(), reason="local model server not running")
def test_live_server_returns_a_listed_value():
    assert classify("what's sitting in pipeline") in METRICS + ("unsupported",)
