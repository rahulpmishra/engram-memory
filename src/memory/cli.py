import argparse
from importlib import import_module

DEFAULT_MODEL = "gemini-3.1-flash-lite"

# Each command is cmd_<name> in its module, imported only when that command runs.
MODULES = {
    "ingest": "memory.ingest",
    "chat": "memory.chat",
    "list": "memory.forget",
    "delete": "memory.forget",
    "eval": "memory.eval",
    "cost": "memory.cost",
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="memory", description="Memory layer for a chat assistant")
    parser.add_argument("--db", default="memory.db", help="SQLite file (default: memory.db)")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="replay conversations and print each changelog")
    ingest.add_argument("file")
    ingest.add_argument("--model", default=DEFAULT_MODEL)

    chat = commands.add_parser("chat", help="demo chat; extraction runs on exit")
    chat.add_argument("--user", required=True)

    list_ = commands.add_parser("list", help="every memory of a user")
    list_.add_argument("--user", required=True)

    delete = commands.add_parser("delete", help="delete one memory; same code path as forget")
    delete.add_argument("--user", required=True)
    delete.add_argument("memory_id", type=int)

    eval_ = commands.add_parser("eval", help="run the eval and print the results table")
    eval_.add_argument("--set", choices=["dev", "holdout", "adversarial"], default="dev")
    eval_.add_argument("--model", default=DEFAULT_MODEL)

    cost = commands.add_parser("cost", help="cost per user per month from usage_log")
    cost.add_argument("--convs-per-month", type=int)

    args = parser.parse_args()
    getattr(import_module(MODULES[args.command]), f"cmd_{args.command}")(args)
