"""Cost per user per month from logged tokens: extraction, plus memory's share of each reply."""

from contextlib import closing

from . import db

# USD per 1M tokens (input, output, cached input), checked 8 Dec 2026.
PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50, 0.025),
    "gemini-3.6-flash": (0.75, 3.75, 0.075),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
}


def per_conversation(conn) -> tuple[int, float, int, float]:
    """Extraction calls and USD per conversation; reply calls and memory USD per reply call.

    One extraction runs per conversation, so the extraction count is the conversation count.
    Of a reply's input only `memory_tokens` counts: the injected memories and the memory tool
    definitions. The base prompt, the conversation and the output are the chat's own cost
    (docs/DESIGN.md, Cost), and the judge is the eval's.
    """
    conversations, extraction, replies, memory = 0, 0.0, 0, 0.0
    for row in conn.execute("SELECT * FROM usage_log WHERE call_type IN ('extract', 'reply')"):
        price_in, price_out, price_cached = PRICES[row["model"]]
        if row["call_type"] == "reply":
            replies += 1
            memory += row["memory_tokens"] * price_in / 1e6
            continue
        conversations += 1
        uncached = row["input_tokens"] - row["cached_tokens"]
        extraction += (
            uncached * price_in
            + row["cached_tokens"] * price_cached
            + (row["output_tokens"] + row["thinking_tokens"]) * price_out
        ) / 1e6
    return conversations, extraction / conversations, replies, memory / replies if replies else 0.0


def cost_per_user_month(conn, *, convs_per_month, turns_per_conversation=None) -> float:
    """Without `turns_per_conversation`, the logged reply calls per conversation are used."""
    conversations, extraction, replies, memory_per_reply = per_conversation(conn)
    if turns_per_conversation is None:
        turns_per_conversation = replies / conversations
    return convs_per_month * (extraction + turns_per_conversation * memory_per_reply)


def cmd_cost(args) -> None:
    with closing(db.connect(args.db)) as conn:
        if not conn.execute("SELECT 1 FROM usage_log WHERE call_type = 'extract'").fetchone():
            print("no extraction calls logged")
            return
        conversations, extraction, replies, memory_per_reply = per_conversation(conn)
        tokens = conn.execute(
            "SELECT avg(memory_tokens) FROM usage_log WHERE call_type = 'reply'"
        ).fetchone()[0]
        print(f"{conversations} extraction calls logged. Per conversation:")
        print(
            f"  extraction ${extraction:.6f}, "
            f"memory on replies ${replies / conversations * memory_per_reply:.6f} "
            f"({replies} reply calls, {tokens or 0:.0f} memory tokens each)"
        )
        print("Cost per user per month:")
        for n in [args.convs_per_month] if args.convs_per_month else [3, 10, 30]:
            print(f"  {n}/month: ${cost_per_user_month(conn, convs_per_month=n):.4f}")
