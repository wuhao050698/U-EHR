"""Adapters between U-EHR and an unmodified AgentEHR checkout."""
import os

from openai import OpenAI

from agentlite.llm import agent_llms

API_PREFIXES = ("gpt-5", "gpt-4", "gpt-3.5", "grok-", "deepseek-", "claude-", "gemini-")


class ToolCallFormat:
    """Agent mixin: use the OpenAI `tool_calls` / `parameters` format for every model."""

    async def load_ehr(self, task):
        await super().load_ehr(task)
        for message in self.messages:
            if message.get("role") == "assistant" and "function" in message:
                call = message.pop("function")
                message.pop("type", None)
                message["tool_calls"] = [{
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }]

    async def get_available_tools(self, tool_list=None):
        tools = await super().get_available_tools(tool_list)
        for tool in tools:
            function = tool["function"]
            if "input_schema" in function:
                function["parameters"] = function.pop("input_schema")
        return tools


class _CappedCompletions:
    """Forwards to `client.chat.completions`, keeping prompt + completion inside the context limit."""

    def __init__(self, completions, llm):
        self._completions, self._llm = completions, llm

    def create(self, **kwargs):
        room = self._llm.max_seq_len - self._llm.token_count(kwargs["messages"], kwargs.get("tools"))
        kwargs["max_tokens"] = min(kwargs["max_tokens"], max(1, room))
        return self._completions.create(**kwargs)


class _Namespace:
    def __init__(self, **attributes):
        self.__dict__.update(attributes)


class ServerLLM(agent_llms.VLLMServer):
    """vLLM backend that also shortens a single over-long message, such as a prompt with many memories."""

    def __init__(self, model_args):
        super().__init__(model_args)
        self.client = _Namespace(chat=_Namespace(completions=_CappedCompletions(self.client.chat.completions, self)))

    def _truncate_messages(self, messages, available_tools=None, max_tokens=None):
        messages = super()._truncate_messages(messages, available_tools)  # drops the oldest turns first
        limit = self.max_seq_len - self.max_new_tokens - 1000
        encode = lambda text: self.tokenizer.encode(text, add_special_tokens=False)
        while (excess := self.token_count(messages, available_tools) - limit) > 0:
            lengths = [len(encode(m["content"])) if isinstance(m.get("content"), str) else 0 for m in messages]
            longest = max(range(len(messages)), key=lengths.__getitem__)
            if lengths[longest] == 0:
                break
            kept = encode(messages[longest]["content"])[:max(1, lengths[longest] - excess)]
            messages[longest]["content"] = self.tokenizer.decode(kept, skip_special_tokens=True)
            if len(messages[longest]["content"]) < 100:
                break
        return messages


class ApiLLM(agent_llms.GPT4o):
    """OpenAI-compatible API backend, configured by OPENAI_API_KEY and OPENAI_BASE_URL."""

    def __init__(self, model_args):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Set OPENAI_API_KEY to use an API model (see .env.example).")
        super().__init__(model_args)
        self.client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
        self.input_tokens = self.output_tokens = 0

    def run(self, *args, **kwargs):
        response = super().run(*args, **kwargs)
        if getattr(response, "usage", None):
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
        return response


def get_llm_backend(model_args):
    is_api = model_args.model_name_or_path.lower().startswith(API_PREFIXES)
    return (ApiLLM if is_api else ServerLLM)(model_args)
