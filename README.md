# model-testing

yntax is clean across all modules; the only failure is the missing pyyaml (and vllm/openai) —
  they're listed in requirements.txt and need installing before first run.

  Final layout:

  model-testing/
  ├── requirements.txt
  ├── config.example.yaml
  ├── tests.example.yaml
  └── llm_test/
      ├── __init__.py
      ├── __main__.py
      ├── cli.py        # argparse: run / test / bench
      ├── config.py     # YAML config loader
      ├── backends.py   # OfflineBackend (vllm.LLM) + OnlineBackend (OpenAI client)
      ├── run.py        # single-prompt, file-of-prompts, or interactive REPL
      ├── suite.py      # test-suite runner with contains/regex/length checks
      └── bench.py      # offline batch throughput; online concurrent latency + TTFT

  Quickstart:

  pip install -r requirements.txt
  cp config.example.yaml config.yaml          # then edit `model:`

  # Offline (in-process):
  python -m llm_test -c config.yaml run --prompt "Hello"
  python -m llm_test -c config.yaml run --interactive
  python -m llm_test -c config.yaml test --tests tests.example.yaml
  python -m llm_test -c config.yaml bench --requests 64

  # Online (in another shell, start vLLM first):
  vllm serve <model>
  # then set backend: online in config.yaml and run the same commands
  python -m llm_test -c config.yaml bench --requests 100 --concurrency 16

  Things you may want to extend later: per-test sampling overrides, JSON/JUnit output for CI, a judge:
   check that uses another LLM to score outputs, and tokenizer-aware tokens/sec (currently chars/sec
  to avoid pulling tokenizers in the bench path).

