"""Unit tests for canonical ChatML prompt rendering and causal tool-call serialization."""

from __future__ import annotations

from typing import Any

import pytest

from toolforge.prompts import (
    SYSTEM_PROMPT_HEADER,
    build_messages,
    build_system_prompt,
    render_chatml,
    serialize_calls,
    serialize_tools,
)


class _TokenizerSpy:
    """Mock Hugging Face tokenizer spying on `apply_chat_template` arguments."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        tools: Any = "UNSET_SENTINEL",
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "tools": tools,
            }
        )
        body = "".join(
            f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n" for msg in messages
        )
        suffix = "<|im_start|>assistant\n" if add_generation_prompt else ""
        return f"{body}{suffix}"


def test_chatml_exact_boundaries_inference_vs_training(
    weather_tool: dict[str, Any],
) -> None:
    """Verify exact ChatML delimiters for inference prompt vs. full training sequence."""
    tools = [weather_tool]
    expected = [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "C"}}]

    inf_messages = build_messages("  What is the weather in Tokyo? \n", tools, expected_calls=None)
    assert len(inf_messages) == 2
    assert inf_messages[0]["role"] == "system"
    assert inf_messages[1] == {"role": "user", "content": "What is the weather in Tokyo?"}

    inf_rendered = render_chatml(inf_messages, add_generation_prompt=True, tokenizer=None)
    expected_sys = build_system_prompt(tools)
    assert inf_rendered == (
        f"<|im_start|>system\n{expected_sys}<|im_end|>\n"
        f"<|im_start|>user\nWhat is the weather in Tokyo?<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    assert inf_rendered.endswith("<|im_start|>assistant\n")
    assert "<tool_call>" not in inf_rendered
    assert "<tools>" not in inf_rendered

    train_messages = build_messages("What is the weather in Tokyo?", tools, expected_calls=expected)
    assert len(train_messages) == 3
    assert train_messages[2] == {
        "role": "assistant",
        "content": '[{"name":"get_weather","arguments":{"city":"Tokyo","unit":"C"}}]',
    }

    train_rendered = render_chatml(train_messages, add_generation_prompt=False, tokenizer=None)
    assert train_rendered.startswith(inf_rendered)
    assert train_rendered.endswith("<|im_end|>\n")
    assert not train_rendered.endswith("<|im_start|>assistant\n")
    completion_tail = train_rendered[len(inf_rendered) :]
    assert completion_tail == (
        '[{"name":"get_weather","arguments":{"city":"Tokyo","unit":"C"}}]<|im_end|>\n'
    )


def test_render_chatml_enforces_tools_none_on_tokenizer_spy(
    weather_tool: dict[str, Any],
) -> None:
    """Ensure `apply_chat_template` is always invoked with `tools=None` to suppress XML mode."""
    spy = _TokenizerSpy()
    tools = [weather_tool]
    inf_msgs = build_messages("Check Tokyo weather.", tools, expected_calls=None)
    train_msgs = build_messages(
        "Check Tokyo weather.",
        tools,
        expected_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
    )

    inf_out = render_chatml(inf_msgs, add_generation_prompt=True, tokenizer=spy)
    train_out = render_chatml(train_msgs, add_generation_prompt=False, tokenizer=spy)

    assert len(spy.calls) == 2
    assert spy.calls[0]["tools"] is None
    assert spy.calls[0]["tokenize"] is False
    assert spy.calls[0]["add_generation_prompt"] is True

    assert spy.calls[1]["tools"] is None
    assert spy.calls[1]["tokenize"] is False
    assert spy.calls[1]["add_generation_prompt"] is False

    assert inf_out.endswith("<|im_start|>assistant\n")
    assert train_out.endswith("<|im_end|>\n")


def test_serialize_calls_causal_name_then_sorted_arguments() -> None:
    """Verify `'name'` precedes `'arguments'` while inner argument keys are recursively sorted."""
    # Deliberately place "arguments" before "name" and scramble nested dictionary keys.
    unordered_calls = [
        {
            "arguments": {
                "z_last": 2,
                "a_first": 1,
                "m_nested": {
                    "zeta": [3, {"b": "two", "a": "one"}],
                    "alpha": True,
                },
            },
            "name": "execute_trade",
        }
    ]
    serialized = serialize_calls(unordered_calls)
    assert serialized == (
        '[{"name":"execute_trade","arguments":'
        '{"a_first":1,"m_nested":{"alpha":true,"zeta":[3,{"a":"one","b":"two"}]},"z_last":2}}]'
    )
    assert serialized.index('"name"') < serialized.index('"arguments"')


def test_serialize_calls_empty_abstention_and_unicode() -> None:
    """Verify abstention serializes to `'[]'` and UTF-8 characters remain unescaped."""
    assert serialize_calls([]) == "[]"

    unicode_call = [{"name": "get_weather", "arguments": {"city": "München", "unit": "C"}}]
    rendered = serialize_calls(unicode_call)
    assert rendered == '[{"name":"get_weather","arguments":{"city":"München","unit":"C"}}]'


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_serialize_calls_and_tools_reject_nan_and_infinity(bad_float: float) -> None:
    """Verify `allow_nan=False` strictly rejects NaN, Infinity, and -Infinity."""
    with pytest.raises(ValueError):
        serialize_calls([{"name": "set_alert", "arguments": {"threshold": bad_float}}])

    with pytest.raises(ValueError):
        serialize_tools(
            [
                {
                    "name": "set_alert",
                    "description": "Alert tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"threshold": {"type": "number", "default": bad_float}},
                    },
                }
            ]
        )


def test_system_prompt_header_and_deterministic_tool_catalog(
    weather_tool: dict[str, Any],
) -> None:
    """Ensure `build_system_prompt` embeds `SYSTEM_PROMPT_HEADER` and sorted JSON Schema."""
    prompt = build_system_prompt([weather_tool])
    assert prompt.startswith(SYSTEM_PROMPT_HEADER)
    assert "AVAILABLE_TOOLS:\n[" in prompt
    assert '"additionalProperties": false' in prompt
