import asyncio
import statistics
import time

from llm_test.config import Config


def cmd_bench(cfg: Config, args) -> None:
    if cfg.backend == "offline":
        _bench_offline(cfg, args)
    else:
        asyncio.run(_bench_online(cfg, args))


def _bench_offline(cfg: Config, args) -> None:
    from llm_test.backends import OfflineBackend

    backend = OfflineBackend(cfg.model, cfg.offline)
    prompts = [args.prompt] * args.requests
    t0 = time.perf_counter()
    outs = backend.generate(prompts, cfg.sampling)
    elapsed = time.perf_counter() - t0
    total_chars = sum(len(o) for o in outs)
    print(f"Backend:        offline (vLLM batches internally)")
    print(f"Model:          {cfg.model}")
    print(f"Requests:       {args.requests}")
    print(f"Total time:     {elapsed:.2f}s")
    print(f"Throughput:     {args.requests / elapsed:.2f} req/s")
    print(f"Output chars/s: {total_chars / elapsed:.0f}")


async def _bench_online(cfg: Config, args) -> None:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=cfg.online.get("base_url", "http://localhost:8000/v1"),
        api_key=cfg.online.get("api_key", "EMPTY"),
    )
    sem = asyncio.Semaphore(args.concurrency)
    latencies: list[float] = []
    ttfts: list[float] = []

    async def one() -> int:
        async with sem:
            t0 = time.perf_counter()
            ttft: float | None = None
            stream = await client.chat.completions.create(
                model=cfg.model,
                messages=[{"role": "user", "content": args.prompt}],
                stream=True,
                **cfg.sampling,
            )
            chars = 0
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chars += len(delta)
            latencies.append(time.perf_counter() - t0)
            if ttft is not None:
                ttfts.append(ttft)
            return chars

    t0 = time.perf_counter()
    char_counts = await asyncio.gather(*(one() for _ in range(args.requests)))
    total = time.perf_counter() - t0

    print(f"Backend:        online")
    print(f"Model:          {cfg.model}")
    print(f"Requests:       {args.requests}")
    print(f"Concurrency:    {args.concurrency}")
    print(f"Total time:     {total:.2f}s")
    print(f"Throughput:     {args.requests / total:.2f} req/s")
    print(f"Latency p50:    {statistics.median(latencies) * 1000:.0f}ms")
    print(f"Latency p95:    {_pct(latencies, 0.95) * 1000:.0f}ms")
    if ttfts:
        print(f"TTFT p50:       {statistics.median(ttfts) * 1000:.0f}ms")
        print(f"TTFT p95:       {_pct(ttfts, 0.95) * 1000:.0f}ms")
    print(f"Output chars/s: {sum(char_counts) / total:.0f}")


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[int(round((len(s) - 1) * p))]
