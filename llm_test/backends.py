from abc import ABC, abstractmethod
from typing import Any, Iterator

from llm_test.config import Config


class Backend(ABC):
    @abstractmethod
    def generate(self, prompts: list[str], sampling: dict[str, Any]) -> list[str]: ...

    @abstractmethod
    def chat(
        self,
        messages_batch: list[list[dict[str, str]]],
        sampling: dict[str, Any],
    ) -> list[str]: ...

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict[str, str]],
        sampling: dict[str, Any],
    ) -> Iterator[str]: ...


class OfflineBackend(Backend):
    def __init__(self, model: str, options: dict[str, Any]):
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.llm = LLM(model=model, **options)

    def _params(self, sampling: dict[str, Any]):
        return self._SamplingParams(**sampling)

    def generate(self, prompts, sampling):
        outs = self.llm.generate(prompts, self._params(sampling))
        return [o.outputs[0].text for o in outs]

    def chat(self, messages_batch, sampling):
        outs = self.llm.chat(messages_batch, self._params(sampling))
        return [o.outputs[0].text for o in outs]

    def stream_chat(self, messages, sampling):
        # Offline vLLM has no token streaming API; emit the full result as one chunk.
        yield self.chat([messages], sampling)[0]


class OnlineBackend(Backend):
    def __init__(self, model: str, options: dict[str, Any]):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(
            base_url=options.get("base_url", "http://localhost:8000/v1"),
            api_key=options.get("api_key", "EMPTY"),
        )

    def generate(self, prompts, sampling):
        results = []
        for p in prompts:
            resp = self.client.completions.create(
                model=self.model, prompt=p, **sampling
            )
            results.append(resp.choices[0].text)
        return results

    def chat(self, messages_batch, sampling):
        results = []
        for msgs in messages_batch:
            resp = self.client.chat.completions.create(
                model=self.model, messages=msgs, **sampling
            )
            results.append(resp.choices[0].message.content or "")
        return results

    def stream_chat(self, messages, sampling):
        stream = self.client.chat.completions.create(
            model=self.model, messages=messages, stream=True, **sampling
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def make_backend(cfg: Config) -> Backend:
    if cfg.backend == "offline":
        return OfflineBackend(cfg.model, cfg.offline)
    if cfg.backend == "online":
        return OnlineBackend(cfg.model, cfg.online)
    raise ValueError(f"Unknown backend: {cfg.backend!r} (expected 'offline' or 'online')")
