"""The system under test: the functions the eval calls.

Each name is imported on first use, so a module that is not built yet fails
only the checks that call it.
"""

import importlib

_MODULE = {
    "connect": "db",
    "list_memories": "store",
    "forgotten_sources": "store",
    "ingest_conversation": "ingest",
    "forget": "forget",
    "retrieve": "retrieve",
    "reply": "chat",
    "generate": "llm",
    "cost_per_user_month": "cost",
}


def __getattr__(name):
    return getattr(importlib.import_module(f"memory.{_MODULE[name]}"), name)
