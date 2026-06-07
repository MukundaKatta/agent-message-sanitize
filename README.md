# agent-message-sanitize

Sanitize LLM message lists before you send them to a model API. Zero dependencies, standard library only.

LLM chat APIs (Anthropic, OpenAI-style, and most agent frameworks) reject or
misbehave on malformed message lists: `content: None`, empty strings, empty
content-block arrays, stray roles like `"human"` or `"ai"`, or content blocks
of a type the model does not accept. `agent-message-sanitize` cleans a list of
message dicts in one pass and tells you exactly what it changed, so you can ship
a valid request instead of getting a 400 back.

- Removes messages whose `content` is `None` or effectively empty.
- Normalizes role aliases (`human` → `user`, `ai`/`bot`/`model` → `assistant`).
- Drops empty/whitespace-only text blocks and non-dict blocks.
- Optionally filters content blocks to an allowed set of types.
- Optionally collapses adjacent same-role messages into one.
- Optionally strips unknown top-level keys from each message.
- Returns a `SanitizeResult` with counts and human-readable warnings.
- Never mutates the list or dicts you pass in.

## Install

```bash
pip install agent-message-sanitize
```

Requires Python 3.10+. No third-party dependencies.

## Usage

```python
from agent_message_sanitize import sanitize_messages

messages = [
    {"role": "human", "content": "  Hello!  "},   # alias -> "user"
    {"role": "ai", "content": None},               # dropped (None content)
    {"role": "assistant", "content": "Hi there"},
    {"role": "user", "content": [
        {"type": "text", "text": ""},              # empty block dropped
        {"type": "text", "text": "What's up?"},
    ]},
]

result = sanitize_messages(messages)

print(result.messages)
# [
#   {"role": "user", "content": "  Hello!  "},
#   {"role": "assistant", "content": "Hi there"},
#   {"role": "user", "content": [{"type": "text", "text": "What's up?"}]},
# ]

print(result.removed_count)   # 1  (the None-content message)
print(result.modified_count)  # >= 2 (role normalized + empty block dropped)
print(result.ok)              # False (something changed)
for w in result.warnings:
    print(w)
# message[1]: None content dropped
# message[3]: empty text block dropped
```

Just want the cleaned list?

```python
from agent_message_sanitize import clean_messages

clean = clean_messages(messages)  # same as sanitize_messages(...).messages
```

Collapse consecutive same-role turns (some APIs require strictly alternating
roles):

```python
from agent_message_sanitize import sanitize_messages

messages = [
    {"role": "user", "content": "First question."},
    {"role": "user", "content": "Actually, also this."},
]
result = sanitize_messages(messages, collapse_adjacent_same_role=True)
print(result.messages)
# [{"role": "user", "content": "First question.\n\nActually, also this."}]
```

Keep only the content-block types a given model accepts:

```python
from agent_message_sanitize import sanitize_messages, VALID_BLOCK_TYPES

result = sanitize_messages(messages, allowed_block_types=frozenset({"text", "image"}))
```

## API

### `sanitize_messages(messages, **options) -> SanitizeResult`

Sanitize a list of message dicts. The input is never mutated. Options
(all keyword-only):

| Option | Default | Description |
| --- | --- | --- |
| `normalize_roles` | `True` | Map role aliases to canonical roles (`human`→`user`, `ai`/`bot`/`model`→`assistant`). Case-insensitive. |
| `remove_none_content` | `True` | Drop messages whose `content` is `None`. |
| `remove_empty_content` | `True` | Drop messages whose `content` is an empty/whitespace string or an empty list. |
| `remove_empty_text_blocks` | `True` | Within list content, drop `text` blocks that are empty or whitespace-only. |
| `allowed_block_types` | `None` | If set (a `frozenset`/set of type strings), drop content blocks whose `type` is not in it. |
| `collapse_adjacent_same_role` | `False` | Merge consecutive messages that share a role into one. |
| `collapse_separator` | `"\n\n"` | Separator inserted between merged string contents. |
| `remove_unknown_keys` | `False` | Strip every top-level message key not in `keep_keys`. |
| `keep_keys` | `frozenset({"role", "content"})` | Keys to retain when `remove_unknown_keys` is `True`. |

If every content block in a message is removed, the whole message is dropped.

### `SanitizeResult`

A dataclass returned by `sanitize_messages`:

| Attribute | Type | Description |
| --- | --- | --- |
| `messages` | `list[dict]` | The cleaned messages. |
| `removed_count` | `int` | Number of messages dropped. |
| `modified_count` | `int` | Number of messages changed in place (role normalized, blocks removed, keys stripped, etc.). |
| `warnings` | `list[str]` | Human-readable, index-tagged notes about every change. |
| `ok` | `bool` (property) | `True` only if nothing was removed or modified. |
| `len(result)` | `int` | Number of messages in `result.messages`. |

### Convenience functions

- `clean_messages(messages, **options) -> list[dict]` — same as
  `sanitize_messages(messages, **options).messages`.
- `drop_empty(messages) -> list[dict]` — remove `None`/empty messages and empty
  text blocks only (does not touch roles).
- `normalize_roles(messages) -> list[dict]` — normalize role aliases only
  (keeps empty/`None` content).

### Exported constants

- `ROLE_ALIASES` — mapping of alias → canonical role.
- `VALID_BLOCK_TYPES` — frozenset of the content-block types this library
  recognizes (`text`, `image`, `tool_use`, `tool_result`, `thinking`,
  `redacted_thinking`, `document`).

## Development

Run the test suite (standard library `unittest`, no extra dependencies):

```bash
python3 -m unittest discover -s tests
```

## License

MIT — see [LICENSE](LICENSE).
