import sys

from llm_test.backends import make_backend
from llm_test.config import Config


def cmd_run(cfg: Config, args) -> None:
    backend = make_backend(cfg)

    if args.interactive:
        _interactive(backend, cfg)
    elif args.prompt:
        for chunk in backend.stream_chat(
            [{"role": "user", "content": args.prompt}], cfg.sampling
        ):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")
    elif args.prompts_file:
        with open(args.prompts_file) as f:
            prompts = [line.strip() for line in f if line.strip()]
        outputs = backend.generate(prompts, cfg.sampling)
        for p, o in zip(prompts, outputs):
            print(f"=== {p}\n{o}\n")
    else:
        print("Provide --prompt, --prompts-file, or --interactive", file=sys.stderr)
        sys.exit(2)


def _interactive(backend, cfg: Config) -> None:
    history: list[dict[str, str]] = []
    print("Interactive chat. Ctrl-D to exit, /reset to clear history.")
    while True:
        try:
            user = input("\n>>> ").strip()
        except EOFError:
            print()
            return
        if not user:
            continue
        if user == "/reset":
            history = []
            print("(history cleared)")
            continue
        history.append({"role": "user", "content": user})
        full: list[str] = []
        for chunk in backend.stream_chat(history, cfg.sampling):
            sys.stdout.write(chunk)
            sys.stdout.flush()
            full.append(chunk)
        sys.stdout.write("\n")
        history.append({"role": "assistant", "content": "".join(full)})
