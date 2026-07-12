from trajgym.training.sft.utils import normalize_messages


def test_normalize_messages_sanitizes_tool_call_ids_for_mistral() -> None:
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "a2ba8656-ef97-4f44-a8ac-f8f3ea7c1260",
                    "type": "function",
                    "function": {
                        "name": "shell_command",
                        "arguments": '{"command": "ls"}',
                    },
                },
                {
                    "id": "call_391c698149244a3cb613f299",
                    "type": "function",
                    "function": {
                        "name": "flag_found",
                        "arguments": None,
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "a2ba8656-ef97-4f44-a8ac-f8f3ea7c1260",
            "name": "shell_command",
            "content": "file.txt",
        },
        {
            "role": "tool",
            "tool_call_id": "call_391c698149244a3cb613f299",
            "name": "flag_found",
            "content": "Correct! Flag verified",
        },
    ]

    normalized = normalize_messages(messages)
    tool_calls = normalized[2]["tool_calls"]
    first_id = tool_calls[0]["id"]
    second_id = tool_calls[1]["id"]

    assert normalized[2]["content"] == ""
    assert first_id.isalnum() and len(first_id) == 9
    assert second_id.isalnum() and len(second_id) == 9
    assert first_id != second_id
    assert normalized[3]["tool_call_id"] == first_id
    assert normalized[4]["tool_call_id"] == second_id
    assert tool_calls[0]["function"]["arguments"] == {"command": "ls"}
    assert tool_calls[1]["function"]["arguments"] == {}


def test_normalize_messages_keeps_valid_tool_call_ids() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "Abc123Xy9",
                    "type": "function",
                    "function": {"name": "shell_command", "arguments": "{}"},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "Abc123Xy9",
            "name": "shell_command",
            "content": "ok",
        },
    ]

    normalized = normalize_messages(messages)

    assert normalized[0]["tool_calls"][0]["id"] == "Abc123Xy9"
    assert normalized[1]["tool_call_id"] == "Abc123Xy9"
