"""将文本对话渲染成 Gemma 4 E2B-it 官方模板的提示文本。

提示文本以 `<bos>` 开头。每轮以 `<|turn>` 加角色名和换行开头，
已完成的轮次以 `<turn|>` 和换行结束。输入角色 `assistant` 在模板中写为
`model`，连续的助手消息合并到同一轮。
"""

from collections.abc import Mapping, Sequence


def _render_content(content: object, *, system_header: bool = False, assistant: bool = False) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        if assistant:
            content = "".join(
                part.partition("<|channel>")[0] for part in content.split("<channel|>")
            )
        return content.strip()
    if not isinstance(content, Sequence):
        raise ValueError("Message content must be text, text parts, or None")

    default_type = "text" if system_header else None
    parts = []
    for part in content:
        if not isinstance(part, Mapping) or part.get("type", default_type) != "text":
            raise ValueError("Chat template only supports text content parts")
        text = part.get("text")
        if not isinstance(text, str):
            raise ValueError("Each text content part must contain a text string")
        parts.append(_render_content(text, assistant=assistant))
    if system_header:
        return "".join(part + " " for part in parts)
    return "".join(parts)


def apply_chat_template(
    messages: Sequence[Mapping[str, object]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """将按时间顺序排列的 system、user 和 assistant 消息渲染为字符串。

    每条消息使用 `role` 和 `content`。内容可以是字符串、形如
    `[{"type": "text", "text": "..."}]` 的文本片段列表，或表示空内容的
    `None`。用 `GemmaTokenizer` 实例的 `encode(prompt)` 将渲染结果转成 Token ID。

    `add_generation_prompt=True` 会在末尾开启一个新的 model 轮次。
    下面的例子将上一轮助手的回答与新问题一起交给模型。

    >>> messages = [
    ...     {"role": "system", "content": "请简短回答。"},
    ...     {"role": "user", "content": "法国的首都在哪里？"},
    ...     {"role": "assistant", "content": "巴黎。"},
    ...     {"role": "user", "content": "德国呢？"},
    ... ]
    >>> prompt = apply_chat_template(messages, add_generation_prompt=True)
    >>> print(prompt, end="")
    <bos><|turn>system
    请简短回答。<turn|>
    <|turn>user
    法国的首都在哪里？<turn|>
    <|turn>model
    巴黎。<turn|>
    <|turn>user
    德国呢？<turn|>
    <|turn>model

    `enable_thinking=True` 会在 system 轮次的首行放置 `<|think|>`。
    对话没有开头的 system 消息时，模板会创建一个 system 轮次。

    >>> messages = [{"role": "user", "content": "17 × 24 等于多少？"}]
    >>> print(apply_chat_template(messages, enable_thinking=True), end="")
    <bos><|turn>system
    <|think|>
    <turn|>
    <|turn>user
    17 × 24 等于多少？<turn|>

    助手正文内的推理频道会在渲染时移除。单独提供的 `reasoning` 或
    `reasoning_content` 在最近一条 user 消息之后渲染为推理频道。
    对话中没有 user 消息时，普通消息轮次中提供的推理也会渲染。
    """
    roles = []
    last_user = -1
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role at message {index}: {role!r}")
        if message.get("tool_calls") or message.get("tool_responses"):
            raise ValueError(f"Tool calling is outside the text template (message {index})")
        roles.append(role)
        if role == "user":
            last_user = index

    chunks = ["<bos>"]
    has_system = bool(roles) and roles[0] == "system"
    if has_system or enable_thinking:
        chunks.append("<|turn>system\n")
        if enable_thinking:
            chunks.append("<|think|>\n")
        if has_system:
            chunks.append(_render_content(messages[0].get("content"), system_header=True))
        chunks.append("<turn|>\n")

    for index in range(int(has_system), len(messages)):
        message = messages[index]
        role = roles[index]
        assistant = role == "assistant"
        if not (assistant and index > 0 and roles[index - 1] == "assistant"):
            chunks.append(f"<|turn>{'model' if assistant else role}\n")

        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning and index > last_user:
            if not isinstance(reasoning, str):
                raise ValueError(f"Reasoning at message {index} must be text")
            chunks.extend(("<|channel>thought\n", reasoning, "\n<channel|>"))

        chunks.append(_render_content(message.get("content"), assistant=assistant))
        if not (assistant and index + 1 < len(roles) and roles[index + 1] == "assistant"):
            chunks.append("<turn|>\n")

    if add_generation_prompt:
        chunks.append("<|turn>model\n")
    return "".join(chunks)
