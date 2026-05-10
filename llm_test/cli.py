import argparse

from llm_test.config import Config


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm_test",
        description="Run, test, and benchmark LLMs with vLLM",
    )
    parser.add_argument("--config", "-c", required=True, help="Path to YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run prompts against the model")
    p_run.add_argument("--prompt", help="Single prompt (chat-formatted, streamed)")
    p_run.add_argument("--prompts-file", help="File with one prompt per line (batched)")
    p_run.add_argument("--interactive", action="store_true", help="Interactive REPL")

    p_test = sub.add_parser("test", help="Run a YAML test suite with assertions")
    p_test.add_argument("--tests", "-t", required=True, help="Path to tests YAML")

    p_bench = sub.add_parser("bench", help="Benchmark throughput / latency / TTFT")
    p_bench.add_argument("--prompt", default="Write a haiku about GPUs.")
    p_bench.add_argument("--requests", type=int, default=32)
    p_bench.add_argument(
        "--concurrency", type=int, default=8,
        help="In-flight requests (online backend only)",
    )

    args = parser.parse_args()
    cfg = Config.load(args.config)

    if args.cmd == "run":
        from llm_test.run import cmd_run
        cmd_run(cfg, args)
    elif args.cmd == "test":
        from llm_test.suite import cmd_test
        cmd_test(cfg, args)
    elif args.cmd == "bench":
        from llm_test.bench import cmd_bench
        cmd_bench(cfg, args)
