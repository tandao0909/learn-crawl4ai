from typing import Any, Dict, List

from openai import OpenAI

from config import MAX_TOKENS, MODEL, OPENAI_API_KEY, TEMPERATURE
from tools import registry, specs


class Agent:
    def __init__(self, system_prompt: str | None = None):
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.messages: List[Dict[str, Any]] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})
        self._tools = registry()
        self._tool_specs = specs()

    def ask(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        while True:
            resp = self.client.chat.completions.create(
                model=MODEL,
                messages=self.messages,
                tools=self._tool_specs,
                tool_choice="auto",
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            choice = resp.choices[0]
            msg = choice.message

            if getattr(msg, "tool_calls", None):
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": msg.tool_calls,
                    }
                )
                for call in msg.tool_calls:
                    name = call.function.name
                    args = call.function.arguments or "{}"
                    try:
                        params = _safe_json(args)
                    except Exception:
                        params = {}
                    result = self._dispatch(name, params)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": name,
                            "content": (
                                result if isinstance(result, str) else str(result)
                            ),
                        }
                    )
                continue

            text = msg.content or ""
            self.messages.append({"role": "assistant", "content": text})
            return text

    def _dispatch(self, name: str, params: Dict[str, Any]) -> str:
        fn = self._tools.get(name)
        if not fn:
            return f"Tool '{name}' not found."
        try:
            return fn(**params)
        except TypeError:
            return fn(*params.values())
        except Exception as exc:
            return f"Error in tool '{name}': {exc}"


def _safe_json(s: str) -> Dict[str, Any]:
    import json

    return json.loads(s)
