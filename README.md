# model-testing

A small CLI that estimates the hardware required to run a HuggingFace model.
It fetches the model's metadata, `config.json`, and file tree from the
HuggingFace Hub, then reports disk space, parameter count, KV-cache cost, and
which GPUs can run the model at which context lengths and precisions.

## Requirements

- Python 3.8+
- Standard library only for the **stdout** and **Markdown** reports.
- For **PDF** reports: `pip install matplotlib`.
- For the **Postgres + dashboard** stack: `pip install -r requirements.txt`
  and a running `containerd` daemon — see [Dashboard](#dashboard).

## Usage

Print a report to the terminal:

```bash
python analyze.py <huggingface-model-id>
```

Save reports — by default `--report` writes both Markdown and PDF to
`reports/<model>.{md,pdf}`:

```bash
python analyze.py <model_id> --report
python analyze.py <model_id> -o path/to/report.pdf      # PDF only
python analyze.py <model_id> -o path/to/report.md       # Markdown only
python analyze.py <model_id> -o foo.md -o foo.pdf       # both, custom paths
python analyze.py <model_id> --report --report-dir docs/models   # custom dir
```

The PDF is a 3-page report:

1. **Cover** — model title, metadata, quick facts (parameters, native context,
   disk, KV-cache cost, training VRAM), and the architecture summary.
2. **VRAM chart** — grouped bar chart of total VRAM by precision and context
   length, plus a data table.
3. **GPU heatmap** — color-coded grid of every supported GPU × precision,
   with the maximum context length each combination supports.

### Examples

```bash
python analyze.py gpt2
python analyze.py mistralai/Mistral-7B-Instruct-v0.2 --report
python analyze.py meta-llama/Llama-3.1-8B --batch 4 --contexts 4K,16K,64K
python analyze.py google/gemma-4-E2B-it --report --params 5B
```

### Flags

| Flag | Description |
| --- | --- |
| `-r`, `--report` | Write Markdown **and** PDF reports to `<report-dir>/<model>.{md,pdf}`. |
| `-o`, `--out PATH` | Write a single report to an exact path. Format inferred from extension: `.md` → Markdown, `.pdf` → PDF. Pass `-o` twice to write both. |
| `--report-dir DIR` | Directory for `--report` output (default: `reports`). |
| `--batch N` | Batch size used in the VRAM math (default: 1). |
| `--contexts 2K,8K,...` | Context lengths to evaluate (default: 2K, 8K, 32K, 128K). Accepts `2048`, `2K`, etc. |
| `--params 7B` | Override the inferred parameter count (`7B`, `500M`, `5.4e9`). Useful when the config under-declares dtype and the auto-estimate is wrong. |
| `--db [DSN]` | Upsert all results into Postgres. With no value uses `$DATABASE_URL`, otherwise the bundled docker-compose default. Pass an explicit DSN to override. |

### Gated or private models

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) to a token that has access to
the repo:

```bash
export HF_TOKEN=hf_xxx...
python analyze.py meta-llama/Llama-3.1-8B
```

## What the report contains

- **Metadata** — author, pipeline tag, library, license, monthly downloads,
  likes.
- **Architecture** — read from `config.json`, recursing into nested blocks
  like `text_config` / `vision_config` / `audio_config` on multimodal models.
- **Disk** — total repo size and weight-file size in the preferred format
  (safetensors > gguf > bin > ...) so multi-framework repos aren't
  double-counted.
- **Parameter count** — preferred from the config when present; otherwise
  estimated from weight-file size and the declared `torch_dtype`.
- **KV cache** — per-token and per-1K-token cost (FP16) plus the model's
  native max context. Computed from the autoregressive tower's
  `num_hidden_layers × num_key_value_heads × head_dim`.
- **Total VRAM matrix** — weights + KV cache + ~1 GB framework overhead, for
  each (precision, context length) at the chosen batch size.
- **GPU compatibility table** — for each of ~13 common single-card GPUs
  (RTX 3060 → B200/MI300X), the maximum context length that fits at FP16,
  INT8, and INT4. `won't fit` means the weights alone exceed VRAM;
  `X (full)` means the model's native max context fits.
- **Full-training estimate** — rough VRAM for fine-tuning with Adam in bf16
  (~16 bytes/param). LoRA/QLoRA needs roughly 10–30% of that.

## Sample reports

The `reports/` directory shows what each output looks like — the Markdown
file has the full text tables; the PDF has a 3-page visual summary with a
colored bar chart for VRAM-vs-context and a green/yellow/red GPU
compatibility heatmap.

## Dashboard

A Streamlit dashboard browses every analyzed model with filters and
interactive charts.

### One-time setup

Postgres runs in a containerd-managed container — no Docker required.
`containerd.sh` wraps the necessary `ctr` calls. Containerd is typically
rootful, so the script auto-prepends `sudo` when needed.

```bash
pip install -r requirements.txt
./containerd.sh up                        # pulls postgres:16, starts on :5432
                                          #   schema.sql is applied on first start
```

Other subcommands: `./containerd.sh down`, `status`, `logs`, `wipe` (drop the
data directory). Data lives in `.containerd/pgdata/` inside the repo.

The default DSN is
`postgresql://model_testing:model_testing@localhost:5432/model_testing`.
Override with `DATABASE_URL` if you point at a different Postgres.

### Populate

Each `analyze.py` run with `--db` upserts the model row, the VRAM matrix,
and the per-GPU compatibility rollup:

```bash
python analyze.py mistralai/Mistral-7B-Instruct-v0.2 --db
python analyze.py google/gemma-4-E2B-it --db --params 5B
python analyze.py Qwen/Qwen2.5-72B-Instruct --db --batch 4
```

`--db` is additive — it works alongside `--report` so you can save the PDF
and persist the data in one shot.

### Run

```bash
streamlit run dashboard.py
# → http://localhost:8501
```

The dashboard provides:

- **Sidebar filters** — model-ID search, parameter-count range, license,
  pipeline tag, batch size, and a "show only models that fit on
  &lt;GPU&gt; at &lt;precision&gt;" cross-filter (with "any fit" vs "full
  native context" modes).
- **Summary metrics** — count, total params, median params, latest analysis
  timestamp.
- **Filterable model table** — sortable, with native context, model type,
  license, weight size, downloads, likes.
- **Per-model detail** — pick any row to see metadata cards, an interactive
  Plotly bar chart of total VRAM by precision and context, and the GPU
  compatibility heatmap (red = won't fit, yellow = partial, green = full
  native context).
- **Raw inspectors** — collapsible JSON viewers for the model row and the
  full HuggingFace `config.json`.

### Schema

Three tables (see `schema.sql`):

| Table | Granularity |
| --- | --- |
| `models` | one row per model — metadata + flat architecture + raw config/info JSON. |
| `vram_matrix` | one row per (model, precision, context, batch). |
| `gpu_compatibility` | one row per (model, GPU, precision, batch) — fits / max_context / fits_full. |

## Caveats

- VRAM numbers are first-order estimates. Real usage depends on the serving
  framework (vLLM, llama.cpp, transformers, TGI), KV-cache quantization,
  tensor/pipeline parallelism, and per-request scratch buffers.
- KV cache is assumed FP16. Frameworks that support FP8/INT8 KV cache fit
  roughly 2-4× more context than the table shows.
- Models that don't fit on a single GPU in the table can still be sharded
  across multiple GPUs (TP / PP) — that's not modelled here.
- Parameter counts inferred from file sizes assume the dtype declared in the
  config. If neither the top-level nor any nested config sets `torch_dtype`,
  the script falls back to FP32, which can under-count params by ~2× on
  BF16/FP16 repos. Use `--params 5B` to override in that case.
- Pre-quantized repos (GPTQ, AWQ, GGUF) report at their on-disk precision, so
  the FP32/FP16 rows aren't meaningful for them.
- Sliding-window attention (used by some Gemma / Mistral variants) reduces
  effective KV cache for many layers; this script assumes full-context KV
  cache, so its numbers are an upper bound for those models.
