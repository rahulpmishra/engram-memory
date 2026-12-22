import os
import time
from functools import cache
from pathlib import Path

from google import genai
from google.genai import errors, types

from . import store

TRIES = 5


@cache
def _client() -> genai.Client:
    if "GEMINI_API_KEY" not in os.environ:
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            name, found, value = line.partition("=")
            if found and not name.startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))
    # gemini-3-flash-preview is served on v1beta only; the SDK default here is v1.
    return genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def generate(
    conn, *, model, call_type, system, contents, schema=None, tools=None, memory_share=0.0
) -> types.GenerateContentResponse:
    config = types.GenerateContentConfig(system_instruction=system, tools=tools)
    if schema:
        config.response_mime_type = "application/json"
        config.response_schema = schema
    if model.startswith("gemini-3"):
        # Gemini 3.x cannot turn thinking off, and thinking tokens bill as output.
        config.thinking_config = types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    for attempt in range(TRIES):
        start = time.perf_counter()
        try:
            response = _client().models.generate_content(
                model=model, contents=contents, config=config
            )
            break
        except errors.APIError as error:
            if error.code not in (429, 503) or attempt == TRIES - 1:
                raise
            time.sleep(2**attempt)
    usage = response.usage_metadata
    store.log_usage(
        conn,
        model=model,
        call_type=call_type,
        input_tokens=usage.prompt_token_count or 0,
        cached_tokens=usage.cached_content_token_count or 0,
        output_tokens=usage.candidates_token_count or 0,
        thinking_tokens=usage.thoughts_token_count or 0,
        latency_ms=round((time.perf_counter() - start) * 1000),
        # the part of the input that is memories and memory tools, for the cost estimate
        memory_tokens=round((usage.prompt_token_count or 0) * memory_share),
    )
    return response
