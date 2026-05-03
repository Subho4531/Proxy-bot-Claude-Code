# API Router — Design & Implementation Plan

## Overview

A pluggable, priority-aware API router that sits between your messaging platforms (Discord, Telegram) and LLM providers (OpenAI-compatible, NVIDIA NIM, Anthropic-protocol). On the first request for a model, all configured provider sets race in parallel — the fastest winner earns priority 1. Subsequent requests route to priority 1 until failure, at which point the router demotes and falls back automatically.

---

## Project Structure

```
router/
├── main.py                        # FastAPI app entry point, lifespan hooks
├── config.py                      # Pydantic Settings — env vars, provider catalog
│
├── core/
│   ├── models.py                  # Anthropic-protocol request/response Pydantic models
│   ├── router.py                  # Central RouterEngine — race, route, fallback
│   ├── priority.py                # PriorityRegistry — set state machine, cooldown logic
│   └── queue.py                   # TreeMessageQueue — custom async queue management
│
├── providers/
│   ├── base.py                    # Abstract ProviderSet base class
│   ├── openai_compat.py           # Generic OpenAI-compatible transport (httpx)
│   ├── nvidia_nim.py              # NVIDIA NIM specific client
│   └── catalog.py                 # ProviderCatalog — loads sets from config at startup
│
├── platforms/
│   ├── base.py                    # Abstract MessagingAdapter interface
│   ├── discord_adapter.py         # Discord bot adapter
│   ├── telegram_adapter.py        # Telegram bot adapter
│   └── factory.py                 # Platform factory — returns adapter by name
│
├── api/
│   ├── routes.py                  # FastAPI routers — /v1/messages, /health, /admin
│   └── sse.py                     # SSE streaming helpers
│
├── utils/
│   ├── whisper.py                 # Local Whisper voice transcription wrapper
│   └── backoff.py                 # Exponential backoff helpers for cooldown
│
├── cli/
│   └── manage.py                  # argparse CLI — start, reload, list-sets, reset-priority
│
└── tests/
    ├── test_router.py
    ├── test_priority.py
    ├── test_providers.py
    └── test_platforms.py
```

---

## Data Models (`core/models.py` — Pydantic)

```python
# A single provider+key combination — the atomic unit of the router
class ProviderSet(BaseModel):
    id: str                          # e.g. "openai-key1", "groq-key2"
    provider: str                    # "openai" | "groq" | "nvidia_nim" | etc.
    api_key: str
    base_url: str                    # provider endpoint
    model_alias: str                 # model name as the provider expects it
    priority: int = 0                # 1 = best, 2/3 = fallback, -1 = blocked
    status: str = "active"           # "active" | "cooldown" | "dead"
    cooldown_until: float = 0.0      # unix timestamp
    avg_latency_ms: float = 0.0      # rolling average, updated after each race

# Router-facing request/response — Anthropic protocol
class RouterRequest(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = False
    max_tokens: int = 1024
    system: str | None = None

class RouterResponse(BaseModel):
    id: str
    model: str
    content: list[ContentBlock]
    usage: Usage
    provider_set_id: str             # which set served this response
```

---

## Provider Layer (`providers/`)

### Base Class (`providers/base.py`)

```python
class BaseProviderSet(ABC):
    def __init__(self, config: ProviderSet): ...

    @abstractmethod
    async def complete(self, request: RouterRequest) -> RouterResponse: ...

    @abstractmethod
    async def stream(self, request: RouterRequest) -> AsyncIterator[str]: ...

    async def health_check(self) -> float:
        # Sends a minimal 1-token probe, returns latency_ms or raises
        ...
```

### OpenAI-Compatible (`providers/openai_compat.py`)

Uses `httpx.AsyncClient`. Translates `RouterRequest` → OpenAI `/v1/chat/completions` format. Handles SSE chunks for streaming. Raises `RateLimitError` on 429, `ProviderError` on 5xx.

### NVIDIA NIM (`providers/nvidia_nim.py`)

Extends `openai_compat.py` — NIM exposes an OpenAI-compatible API but with custom auth headers and endpoint paths. Override `_build_headers()` and `_build_url()`.

### Provider Catalog (`providers/catalog.py`)

Reads all sets from `config.py` (loaded from `.env` / Pydantic Settings) at startup. Returns a `dict[model_name, list[BaseProviderSet]]` — all sets that can serve a given model.

```python
class ProviderCatalog:
    def sets_for_model(self, model: str) -> list[BaseProviderSet]: ...
    def get_set(self, set_id: str) -> BaseProviderSet: ...
    def register(self, set: BaseProviderSet): ...   # for runtime additions
```

---

## Priority System (`core/priority.py`)

### State Machine per Set

```
active  ──(429 / timeout)──►  cooldown  ──(TTL expired)──►  active
active  ──(5xx repeated)───►  dead
cooldown ──(manual reset)──►  active
```

### PriorityRegistry

```python
class PriorityRegistry:
    # Keyed by model name → ordered list of sets by priority
    _registry: dict[str, list[ProviderSet]]

    def best(self, model: str) -> ProviderSet | None:
        # Returns highest priority set with status == "active"
        # and cooldown_until < now()

    def demote(self, set_id: str, reason: str):
        # Sets priority = -1, status = "cooldown"
        # Schedules re-evaluation after cooldown TTL (backoff.py)

    def promote(self, set_id: str, rank: int, latency_ms: float):
        # Sets priority = rank, updates avg_latency_ms

    def needs_race(self, model: str) -> bool:
        # True if no race has been run yet, or TTL since last race expired,
        # or all sets are at priority 0 (unranked)
```

### Cooldown TTL

Use exponential backoff from `utils/backoff.py`. First failure: 60s. Second: 120s. Third: 300s. Cap at 3600s. Reset on successful response.

---

## Router Engine (`core/router.py`)

This is the heart of the system.

```python
class RouterEngine:
    def __init__(self, catalog: ProviderCatalog, registry: PriorityRegistry): ...

    async def handle(self, request: RouterRequest) -> RouterResponse:
        model = request.model

        if self.registry.needs_race(model):
            return await self._race(request)
        else:
            return await self._route(request)

    async def _race(self, request: RouterRequest) -> RouterResponse:
        sets = self.catalog.sets_for_model(request.model)
        # Dispatch all sets simultaneously with asyncio.gather / as_completed
        # First to succeed → promote to priority 1, 2, 3... by finish order
        # Return winner's response immediately
        # Cancel remaining tasks after winner is confirmed
        ...

    async def _route(self, request: RouterRequest) -> RouterResponse:
        # Walk sets ordered by priority (1 first)
        # On success → return response
        # On RateLimitError / ProviderError → demote set, try next
        # On all sets exhausted → raise RouterExhaustedError
        ...
```

### Race Implementation Detail

Use `asyncio.as_completed` rather than `asyncio.gather`. This lets you return the first winner immediately without waiting for slower sets to finish, and then cancel them cleanly.

```python
tasks = {asyncio.create_task(s.complete(request)): s for s in sets}
for coro in asyncio.as_completed(tasks):
    try:
        result = await coro
        rank = 1
        for remaining_task, remaining_set in tasks.items():
            if not remaining_task.done():
                remaining_task.cancel()
            else:
                self.registry.promote(remaining_set.id, rank, ...)
                rank += 1
        return result
    except Exception:
        continue
raise RouterExhaustedError("All sets failed during race")
```

### Re-race Triggers

| Trigger | Action |
|---|---|
| `needs_race` returns True (no rank yet) | Run full race |
| Priority 1 set fails | Demote → fallback chain; schedule background re-race after TTL |
| All sets exhausted | Raise error; reset priorities; re-race on next request |
| Periodic TTL (configurable, default 5 min) | Background task calls `_race` with a lightweight probe |

---

## FastAPI Layer (`api/routes.py`)

```python
POST /v1/messages          # Main inference endpoint — Anthropic protocol
GET  /health               # Returns status of all provider sets + priorities
POST /admin/reset/{model}  # Force re-race for a model
POST /admin/set/{set_id}/disable   # Manually mark a set dead
POST /admin/set/{set_id}/enable    # Restore a dead/cooldown set
GET  /admin/sets           # List all sets and their current priority/status
```

### SSE Streaming (`api/sse.py`)

Wraps `provider.stream()` and re-emits chunks as `text/event-stream`. On mid-stream provider failure, the SSE connection is closed with an error event — the client is responsible for retry.

---

## Message Queue (`core/queue.py`)

A tree-based async queue where each node represents a conversation branch. Used to manage multi-turn context for Discord/Telegram threads.

```python
class TreeMessageQueue:
    # Root nodes = new conversations
    # Child nodes = replies / branches
    # Each node holds: role, content, platform_message_id, parent_id

    async def push(self, message: QueuedMessage) -> str: ...   # returns node id
    async def get_thread(self, node_id: str) -> list[Message]: ...
    # Walks from node_id up to root — builds the full conversation history
    # to inject as `messages` in RouterRequest
```

This is what allows the router to serve threaded Discord replies and Telegram reply chains as coherent multi-turn conversations.

---

## Messaging Platform Layer (`platforms/`)

### Abstract Adapter (`platforms/base.py`)

```python
class MessagingAdapter(ABC):
    @abstractmethod
    async def start(self): ...

    @abstractmethod
    async def stop(self): ...

    @abstractmethod
    async def send(self, channel_id: str, text: str): ...

    @abstractmethod
    async def on_message(self, handler: Callable[[IncomingMessage], Awaitable]): ...
```

### Platform Factory (`platforms/factory.py`)

```python
def get_adapter(platform: str, config: Settings) -> MessagingAdapter:
    match platform:
        case "discord":  return DiscordAdapter(config.discord_token)
        case "telegram": return TelegramAdapter(config.telegram_token)
        case _: raise ValueError(f"Unknown platform: {platform}")
```

Platforms are opt-in — only instantiated if the corresponding token is set in `.env`.

---

## Configuration (`config.py` — Pydantic Settings)

```python
class Settings(BaseSettings):
    # Provider sets defined as a JSON list in env or .env file
    provider_sets: list[ProviderSetConfig]

    # Platform tokens (optional)
    discord_token: str | None = None
    telegram_token: str | None = None

    # Router tuning
    race_ttl_seconds: int = 300         # How long before a re-race is triggered
    cooldown_base_seconds: int = 60     # Base cooldown after a set fails
    max_cooldown_seconds: int = 3600

    # Whisper
    whisper_model: str = "base"

    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__")
```

Provider sets in `.env`:

```env
PROVIDER_SETS='[
  {"id":"openai-key1","provider":"openai","api_key":"sk-...","base_url":"https://api.openai.com/v1","model_alias":"gpt-4o"},
  {"id":"groq-key1","provider":"groq","api_key":"gsk_...","base_url":"https://api.groq.com/openai/v1","model_alias":"llama3-8b-8192"},
  {"id":"nim-key1","provider":"nvidia_nim","api_key":"nvapi-...","base_url":"https://integrate.api.nvidia.com/v1","model_alias":"meta/llama3-70b-instruct"}
]'
```

---

## Utilities

### Whisper (`utils/whisper.py`)

Wraps the `whisper` library. Exposes a single async function:

```python
async def transcribe(audio_bytes: bytes, model: str = "base") -> str:
    # Runs whisper in a thread pool executor to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_transcribe, audio_bytes, model)
```

Used by Discord/Telegram adapters when a voice message is received — transcription result is injected into the message queue as a user turn.

### Backoff (`utils/backoff.py`)

```python
def cooldown_seconds(failure_count: int, base: int = 60, cap: int = 3600) -> int:
    return min(base * (2 ** (failure_count - 1)), cap)
```

---

## CLI (`cli/manage.py`)

```bash
python -m cli.manage start                   # Start uvicorn + platform adapters
python -m cli.manage list-sets               # Print all sets and priorities
python -m cli.manage reset-priority <model>  # Force re-race for a model
python -m cli.manage disable-set <set_id>    # Mark a set dead
python -m cli.manage enable-set <set_id>     # Restore a set
```

Uses `subprocess` to manage the uvicorn process lifecycle when invoked as a supervisor.

---

## Implementation Order

1. `config.py` + `core/models.py` — data contracts first
2. `providers/base.py` + `providers/openai_compat.py` — basic completion works
3. `core/priority.py` — state machine in isolation, unit-tested
4. `core/router.py` — race + route logic, unit-tested with mock providers
5. `api/routes.py` — wire FastAPI endpoints, manual smoke test
6. `api/sse.py` — streaming support
7. `providers/nvidia_nim.py` — extend openai_compat
8. `providers/catalog.py` — multi-set loading from config
9. `core/queue.py` — tree queue for conversation threading
10. `platforms/` — Discord + Telegram adapters
11. `utils/whisper.py` — voice transcription
12. `cli/manage.py` — management CLI
13. Full test suite + pre-commit hooks

---

## Testing Strategy

```
tests/
├── test_priority.py     # Unit — state machine transitions, cooldown TTL
├── test_router.py       # Unit — race logic, fallback chain (mock providers)
├── test_providers.py    # Integration — real provider calls behind feature flag
└── test_platforms.py    # Unit — adapter message parsing, factory pattern
```

Use `pytest-asyncio` for all async tests. Mock `httpx.AsyncClient` with `respx` for provider tests. Keep integration tests behind a `@pytest.mark.integration` marker so CI only runs unit tests.

---

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Race mechanism | `asyncio.as_completed` | Returns first winner immediately, cancels rest |
| Priority storage | In-memory `PriorityRegistry` | Fast reads, no DB dependency; resets on restart which forces a fresh race |
| Cooldown strategy | Exponential backoff per set | Avoids thundering herd on a struggling provider |
| Re-race trigger | Failure + periodic TTL | Balances accuracy with overhead |
| Streaming failure | Close SSE, client retries | Keeps server stateless; partial responses not buffered |
| Config format | JSON list in env var | Single `.env` file, works with Docker secrets |    