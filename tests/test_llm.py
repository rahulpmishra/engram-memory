from types import SimpleNamespace

import pytest
from google.genai import errors, types

from memory import llm

PROMPT = "zebra-prompt-text"
SYSTEM = "walrus-system-text"
REPLY = "giraffe-reply-text"


class FakeModels:
    """The network boundary. generate itself runs for real."""

    def __init__(self, usage):
        self.usage = usage
        self.requests = []
        self.failures = []

    def generate_content(self, *, model, contents, config):
        self.requests.append(SimpleNamespace(model=model, contents=contents, config=config))
        if self.failures:
            raise self.failures.pop(0)
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(content=types.Content(role="model", parts=[types.Part(text=REPLY)]))
            ],
            usage_metadata=self.usage,
        )


@pytest.fixture
def models(monkeypatch):
    models = FakeModels(
        types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1200,
            cached_content_token_count=900,
            candidates_token_count=80,
            thoughts_token_count=20,
        )
    )
    monkeypatch.setattr(llm, "_client", lambda: SimpleNamespace(models=models))
    return models


@pytest.fixture
def sleeps(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    return sleeps


def api_error(code):
    kind = errors.ClientError if code < 500 else errors.ServerError
    return kind(code, {"error": {"code": code, "message": "try later"}})


def call(conn, model="gemini-3.1-flash-lite", **kwargs):
    return llm.generate(
        conn, model=model, call_type="extract", system=SYSTEM, contents=PROMPT, **kwargs
    )


def test_generate_returns_the_response_and_logs_one_usage_row(conn, models):
    response = call(conn)

    assert response.text == REPLY
    rows = [dict(row) for row in conn.execute("SELECT * FROM usage_log")]
    latency = rows[0].pop("latency_ms")
    assert rows == [
        {
            "model": "gemini-3.1-flash-lite",
            "call_type": "extract",
            "input_tokens": 1200,
            "cached_tokens": 900,
            "output_tokens": 80,
            "thinking_tokens": 20,
            "memory_tokens": 0,
        }
    ]
    assert isinstance(latency, int) and latency >= 0

    call(conn)
    assert conn.execute("SELECT count(*) FROM usage_log").fetchone()[0] == 2


def test_missing_token_counts_are_logged_as_zero(conn, models):
    models.usage = types.GenerateContentResponseUsageMetadata(prompt_token_count=10)
    call(conn)
    row = conn.execute("SELECT * FROM usage_log").fetchone()
    assert (row["cached_tokens"], row["output_tokens"], row["thinking_tokens"]) == (0, 0, 0)


@pytest.mark.parametrize("model", ["gemini-3.1-flash-lite", "gemini-3.6-flash"])
def test_gemini_3_models_get_minimal_thinking(conn, models, model):
    call(conn, model=model)
    config = models.requests[0].config
    assert config.thinking_config == types.ThinkingConfig(
        thinking_level=types.ThinkingLevel.MINIMAL
    )


def test_gemini_2_5_gets_no_thinking_config(conn, models):
    call(conn, model="gemini-2.5-flash-lite")
    assert models.requests[0].config.thinking_config is None


def test_request_carries_system_contents_schema_and_tools(conn, models):
    schema = {"type": "object", "properties": {"op": {"type": "string"}}}

    def remember(text: str) -> str:
        """Remember a fact."""
        return text

    call(conn)
    plain = models.requests[0]
    assert (plain.model, plain.contents) == ("gemini-3.1-flash-lite", PROMPT)
    assert plain.config.system_instruction == SYSTEM
    assert plain.config.response_mime_type is None
    assert plain.config.tools is None

    call(conn, schema=schema, tools=[remember])
    config = models.requests[1].config
    assert config.response_mime_type == "application/json"
    assert config.response_schema == schema
    assert config.tools == [remember]


def test_no_prompt_or_reply_text_is_logged(conn, models, db_path, capfd, caplog):
    call(conn)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    stored = db_path.read_bytes()
    out, err = capfd.readouterr()
    for text in [PROMPT, SYSTEM, REPLY]:
        assert text.encode() not in stored
        assert text not in out + err + caplog.text


def test_429_and_503_are_retried_with_exponential_backoff(conn, models, sleeps):
    models.failures = [api_error(429), api_error(503), api_error(429)]

    assert call(conn).text == REPLY
    assert len(models.requests) == 4
    assert sleeps == [1, 2, 4]
    assert conn.execute("SELECT count(*) FROM usage_log").fetchone()[0] == 1


def test_the_fifth_failure_is_raised(conn, models, sleeps):
    models.failures = [api_error(503) for _ in range(6)]

    with pytest.raises(errors.ServerError):
        call(conn)
    assert len(models.requests) == 5
    assert sleeps == [1, 2, 4, 8]
    assert conn.execute("SELECT count(*) FROM usage_log").fetchone()[0] == 0


@pytest.mark.parametrize("code", [400, 404, 500])
def test_other_errors_are_not_retried(conn, models, sleeps, code):
    models.failures = [api_error(code)]

    with pytest.raises(errors.APIError):
        call(conn)
    assert len(models.requests) == 1
    assert sleeps == []


def test_logged_latency_is_the_successful_call_only(conn, models, monkeypatch):
    clock = iter([0.0, 100.0, 100.25])
    monkeypatch.setattr(llm.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    models.failures = [api_error(429)]

    call(conn)
    assert conn.execute("SELECT latency_ms FROM usage_log").fetchone()[0] == 250


def test_memory_share_of_the_input_is_logged_as_memory_tokens(conn, models):
    call(conn, memory_share=0.25)
    assert conn.execute("SELECT memory_tokens FROM usage_log").fetchone()[0] == 300  # of 1200
