from types import SimpleNamespace

import pytest

from memory import cost, db, store

LITE = "gemini-3.1-flash-lite"


def log(conn, call_type, input_tokens, output_tokens, cached=0, thinking=0, memory=0, model=LITE):
    store.log_usage(
        conn,
        model=model,
        call_type=call_type,
        input_tokens=input_tokens,
        cached_tokens=cached,
        output_tokens=output_tokens,
        thinking_tokens=thinking,
        memory_tokens=memory,
        latency_ms=1000,
    )


@pytest.fixture
def logged(conn):
    # 3000 × 0.25 + 250 × 1.50 per 1M tokens = $0.001125
    log(conn, "extract", 3000, 200, thinking=50)
    # 1000 uncached × 0.25 + 1000 cached × 0.025 + 100 × 1.50 = $0.000425
    log(conn, "extract", 2000, 100, cached=1000)
    for _ in range(4):
        # of 1500 input tokens, 400 are the memory block and tool definitions: $0.0001
        log(conn, "reply", 1500, 300, memory=400)
    log(conn, "judge", 5000, 10, model="gemini-3.6-flash")
    return conn


def test_extraction_per_conversation_and_memory_overhead_per_reply_from_the_log(logged):
    conversations, extraction, replies, memory_per_reply = cost.per_conversation(logged)

    assert conversations == 2
    assert extraction == pytest.approx(0.000775)
    assert replies == 4
    assert memory_per_reply == pytest.approx(0.0001)


def test_the_base_prompt_and_the_conversation_on_a_reply_are_not_counted(conn):
    log(conn, "extract", 3000, 200, thinking=50)
    log(conn, "reply", 9000, 300, memory=0)

    assert cost.cost_per_user_month(conn, convs_per_month=1) == pytest.approx(0.001125)


def test_cost_per_user_month_uses_the_logged_replies_per_conversation(logged):
    # 10 × ($0.000775 + 2 replies a conversation × $0.0001)
    assert cost.cost_per_user_month(logged, convs_per_month=10) == pytest.approx(0.00975)


def test_cost_per_user_month_with_given_turns_per_conversation(logged):
    # the eval logs one reply per probe, not per turn, so it passes the dataset's turns
    cost_6_turns = cost.cost_per_user_month(logged, convs_per_month=10, turns_per_conversation=6)
    assert cost_6_turns == pytest.approx(10 * (0.000775 + 6 * 0.0001))


def test_no_reply_logged_costs_extraction_only(conn):
    log(conn, "extract", 3000, 200, thinking=50)

    assert cost.cost_per_user_month(conn, convs_per_month=2) == pytest.approx(0.00225)


def test_each_row_is_priced_at_its_own_models_rates(conn):
    log(conn, "extract", 1_000_000, 1_000_000, model="gemini-3-flash-preview")
    assert cost.cost_per_user_month(conn, convs_per_month=1) == pytest.approx(3.50)


def test_an_unpriced_model_raises(conn):
    log(conn, "extract", 100, 10, model="gemini-9-unknown")
    with pytest.raises(KeyError):
        cost.cost_per_user_month(conn, convs_per_month=1)


def test_cmd_cost_prints_the_split_and_the_months(db_path, capsys):
    with db.connect(db_path) as conn:
        log(conn, "extract", 3000, 200, thinking=50)
        log(conn, "reply", 2220, 300, memory=400)
        log(conn, "reply", 2220, 300, memory=400)

    cost.cmd_cost(SimpleNamespace(db=db_path, convs_per_month=None))
    out = capsys.readouterr().out
    assert "1 extraction calls" in out
    assert "extraction $0.001125" in out
    assert "memory on replies $0.000200 (2 reply calls, 400 memory tokens each)" in out
    for line in ("3/month: $0.0040", "10/month: $0.0132", "30/month: $0.0398"):
        assert line in out

    cost.cmd_cost(SimpleNamespace(db=db_path, convs_per_month=12))
    out = capsys.readouterr().out
    assert "12/month: $0.0159" in out
    assert "3/month" not in out


def test_cmd_cost_on_an_empty_log_says_so(db_path, capsys):
    cost.cmd_cost(SimpleNamespace(db=db_path, convs_per_month=None))
    assert capsys.readouterr().out.strip() == "no extraction calls logged"
