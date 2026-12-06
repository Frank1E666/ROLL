from roll.pipeline.agentic.env_manager.message_tracker import MessageTracker


class FakeQwenToolTokenizer:
    """Char-level tokenizer whose chat template, like Qwen's, puts consecutive tool responses in one user turn."""

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, token_ids):
        return "".join(chr(token_id) for token_id in token_ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=False, **kwargs):
        text = ""
        for index, message in enumerate(messages):
            if message["role"] == "tool":
                if index == 0 or messages[index - 1]["role"] != "tool":
                    text += "<|im_start|>user"
                text += f"\n<tool_response>\n{message['content']}\n</tool_response>"
                if index == len(messages) - 1 or messages[index + 1]["role"] != "tool":
                    text += "<|im_end|>\n"
                continue
            text += f"<|im_start|>{message['role']}\n{message['content']}"
            for tool_call in message.get("tool_calls") or []:
                text += f"\n<tool_call>\n{tool_call['function']['name']}\n</tool_call>"
            text += "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return self.encode(text) if tokenize else text


def record_rendered_response(tracker, tokenizer, history, response):
    """Record `response` with the ids the chat template gives it, ending at <|im_end|> like a generated turn."""
    prompt_ids = tokenizer.apply_chat_template(history, add_generation_prompt=True)
    response_ids = tokenizer.apply_chat_template(history + [response])[len(prompt_ids) : -1]
    tracker.record_response(
        msg_pos=len(history), resp_msg=response, response_ids=response_ids, logprobs=[0.0] * len(response_ids)
    )


def test_consecutive_tool_responses_share_one_turn():
    tokenizer = FakeQwenToolTokenizer()
    tracker = MessageTracker(tokenizer)
    tool_calls = [
        {"id": "call_0", "type": "function", "function": {"name": "read_a", "arguments": "{}"}},
        {"id": "call_1", "type": "function", "function": {"name": "read_b", "arguments": "{}"}},
    ]
    messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
    tracker.process_messages(messages)
    assistant = {"role": "assistant", "content": "CALL", "tool_calls": tool_calls}
    record_rendered_response(tracker, tokenizer, messages, assistant)

    messages = messages + [
        assistant,
        {"role": "tool", "tool_call_id": "call_0", "content": "CONTENTS_A"},
        {"role": "tool", "tool_call_id": "call_1", "content": "CONTENTS_B"},
    ]
    input_ids = tracker.process_messages(messages)

    expected_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert tokenizer.decode(input_ids) == expected_prompt

    final = {"role": "assistant", "content": "DONE"}
    record_rendered_response(tracker, tokenizer, messages, final)
    (sample,) = tracker.get_trajectory_data(mode="traj")

    # The trajectory ends at the final <|im_end|>, before the newline the template adds after it.
    expected_trajectory = tokenizer.apply_chat_template(messages + [final], tokenize=False)[:-1]
    assert tokenizer.decode(sample["token_ids"]) == expected_trajectory
