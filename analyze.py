#!/usr/bin/env python3
"""Analyze the hardware requirements to run a HuggingFace model."""

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request


HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co/{model_id}/resolve/main/{filename}"

# Order of preference — pick the first format with files present so we don't
# double-count repos that ship the same weights in multiple frameworks.
WEIGHT_FORMAT_PRIORITY = (".safetensors", ".gguf", ".bin", ".pt", ".pth",
                          ".onnx", ".h5", ".msgpack", ".ot", ".ckpt")

DTYPE_BYTES = {
    "float32": 4, "fp32": 4,
    "float16": 2, "fp16": 2, "half": 2,
    "bfloat16": 2, "bf16": 2,
    "int8": 1, "int4": 0.5,
}

ARCH_KEYS = ("model_type", "architectures", "hidden_size", "num_hidden_layers",
             "num_attention_heads", "num_key_value_heads", "head_dim",
             "intermediate_size", "vocab_size", "max_position_embeddings",
             "torch_dtype", "quantization_config")

# Precision rows used in every VRAM table.
WEIGHT_BPP = (("FP16/BF16", 2), ("INT8", 1), ("INT4", 0.5))

DEFAULT_CONTEXTS = (2048, 8192, 32768, 131072)

# Curated single-card GPU list (name, VRAM GB).
GPUS = (
    ("RTX 3070 / 4060",         8),
    ("RTX 3060",                12),
    ("RTX 4070",                12),
    ("RTX 4060 Ti / 4070 Ti Super / 4080", 16),
    ("T4",                      16),
    ("RTX 3090 / 4090",         24),
    ("L4 / A10",                24),
    ("RTX 5090",                32),
    ("A100 40GB",               40),
    ("A40 / L40 / L40S / A6000", 48),
    ("A100 / H100 80GB",        80),
    ("H200",                   141),
    ("B200 / MI300X",          192),
)

# Constants for VRAM math.
FRAMEWORK_OVERHEAD = 1 * 1024**3   # ~1 GB for runtime / activations / scratch
KV_CACHE_BPV       = 2             # FP16 KV cache by default


# ---------- HTTP / parsing ----------

def fetch_json(url):
    headers = {"User-Agent": "model-testing/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def fetch_config(model_id):
    try:
        return fetch_json(HF_RESOLVE.format(model_id=model_id, filename="config.json"))
    except urllib.error.HTTPError:
        return None


def fetch_tree(model_id):
    try:
        items = fetch_json(f"{HF_API}/{model_id}/tree/main?recursive=true")
        return {it["path"]: it.get("size", 0) for it in items if it.get("type") == "file"}
    except urllib.error.HTTPError:
        return {}


def find_first(config, key):
    """First occurrence of `key` anywhere in a (possibly nested) config."""
    if not isinstance(config, dict):
        return None
    if key in config:
        return config[key]
    for v in config.values():
        if isinstance(v, dict):
            r = find_first(v, key)
            if r is not None:
                return r
    return None


# ---------- formatting ----------

def human_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def human_tokens(n):
    """4096 -> 4K, 131072 -> 128K, 1234 -> 1234."""
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    if n >= 1024:
        return f"{n / 1024:.1f}K"
    return str(n)


def parse_param_count(s):
    """'7B' -> 7_000_000_000, '500M' -> 500_000_000, '1.2e9' -> 1_200_000_000."""
    s = s.strip().lower()
    m = re.fullmatch(r"([\d.]+)\s*([kmbt]?)", s)
    if m:
        mult = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}[m.group(2)]
        return int(float(m.group(1)) * mult)
    return int(float(s))


def slugify(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


# ---------- weights / params ----------

def pick_weight_format(tree):
    """Pick a single weight format to avoid double-counting mirrored files.
    Returns (total_bytes, ext_used)."""
    for ext in WEIGHT_FORMAT_PRIORITY:
        size = sum(s for p, s in tree.items() if p.endswith(ext))
        if size > 0:
            return size, ext
    return 0, None


def estimate_params(config, weight_size):
    if config:
        for k in ("num_parameters", "n_params", "num_params"):
            v = find_first(config, k)
            if v is not None:
                return int(v)
    if weight_size:
        # Default to FP32 when torch_dtype is missing — older repos (gpt2,
        # bert) ship FP32 without declaring it; modern repos almost always
        # set torch_dtype, sometimes nested under text_config / vision_config.
        dtype = find_first(config or {}, "torch_dtype") or "float32"
        bpp = DTYPE_BYTES.get(str(dtype).lower(), 4)
        return int(weight_size / bpp)
    return None


def architecture_dims(config):
    """Dims used for KV-cache math. For multimodal models, prefer the
    autoregressive text tower (text_config / language_config)."""
    if config is None:
        return None
    candidates = []
    for sub in ("text_config", "language_config", "decoder"):
        v = config.get(sub)
        if isinstance(v, dict):
            candidates.append(v)
    candidates.append(config)
    for c in candidates:
        hidden = c.get("hidden_size")
        layers = c.get("num_hidden_layers")
        heads = c.get("num_attention_heads")
        if hidden and layers and heads:
            return {
                "hidden_size": hidden,
                "num_hidden_layers": layers,
                "num_attention_heads": heads,
                "num_key_value_heads": c.get("num_key_value_heads") or heads,
                "head_dim": c.get("head_dim") or (hidden // heads),
                "max_position_embeddings": c.get("max_position_embeddings") or 4096,
            }
    return None


# ---------- VRAM math ----------

def kv_per_token(dims):
    """KV cache bytes for one token of context, batch=1, FP16."""
    return 2 * dims["num_hidden_layers"] * dims["num_key_value_heads"] \
             * dims["head_dim"] * KV_CACHE_BPV


def total_vram(num_params, dims, weight_bpp, context, batch):
    weights = num_params * weight_bpp
    kv = kv_per_token(dims) * context * batch if dims else 0
    return weights + kv + FRAMEWORK_OVERHEAD


def max_context_for_gpu(num_params, dims, weight_bpp, gpu_vram, batch=1):
    weights = num_params * weight_bpp
    available = gpu_vram - weights - FRAMEWORK_OVERHEAD
    if available <= 0 or dims is None:
        return 0
    per_tok = kv_per_token(dims) * batch
    if per_tok <= 0:
        return 0
    return int(available // per_tok)


def fits_at_min_context(num_params, weight_bpp, gpu_vram):
    """Can the GPU at least hold the weights + framework overhead + 1 token?"""
    return gpu_vram > num_params * weight_bpp + FRAMEWORK_OVERHEAD


def usable_contexts(contexts, dims):
    if not dims:
        return list(contexts)
    cap = dims["max_position_embeddings"]
    out = [c for c in contexts if c <= cap]
    if cap not in out:
        out.append(cap)
    return sorted(set(out))


# ---------- rendering ----------

def fmt_arch(config, indent=1):
    """Recursive architecture printout. Returns list of lines."""
    pad = "  " * indent
    lines = []
    for k, v in config.items():
        if k in ARCH_KEYS:
            lines.append(f"{pad}{k:28s} {v}")
    for k, v in config.items():
        if isinstance(v, dict) and any(sub in v for sub in ARCH_KEYS):
            lines.append(f"{pad}{k}:")
            lines.extend(fmt_arch(v, indent + 1))
    return lines


def fmt_max_ctx(max_ctx, model_max):
    if max_ctx <= 0:
        return "—"
    if max_ctx >= model_max:
        return f"{human_tokens(model_max)} (full)"
    return human_tokens(max_ctx)


def render_text(model_id, info, config, dims, num_params, disk_total,
                weight_size, weight_format, contexts, batch):
    """Plain-text report for stdout."""
    L = []
    L.append(f"=== {info.get('modelId') or model_id} ===")
    L.append(f"Author:          {info.get('author', 'unknown')}")
    L.append(f"Pipeline:        {info.get('pipeline_tag', 'n/a')}")
    L.append(f"Library:         {info.get('library_name', 'n/a')}")
    L.append(f"License:         {(info.get('cardData') or {}).get('license', 'n/a')}")
    L.append(f"Downloads (30d): {info.get('downloads', 0):,}")
    L.append(f"Likes:           {info.get('likes', 0):,}")
    L.append("")

    if config:
        L.append("=== Architecture ===")
        L.extend(fmt_arch(config))
        L.append("")

    L.append("=== Disk ===")
    L.append(f"  Total repo size:    {human_bytes(disk_total)}")
    fmt = f" ({weight_format})" if weight_format else ""
    L.append(f"  Weight files{fmt:<14s} {human_bytes(weight_size)}")
    L.append("")

    if not num_params:
        L.append("Could not estimate parameter count (no config or weight files).")
        return "\n".join(L)

    L.append(f"=== Parameters: ~{num_params/1e9:.2f}B ({num_params:,}) ===")
    L.append("")

    if dims:
        kv = kv_per_token(dims)
        L.append("=== KV cache (FP16) ===")
        L.append(f"  Per token:    {human_bytes(kv)}")
        L.append(f"  Per 1K tokens:{human_bytes(kv * 1024)}")
        L.append(f"  Native max context: {dims['max_position_embeddings']:,} tokens")
        L.append("")

        ctxs = usable_contexts(contexts, dims)
        L.append(f"=== Total VRAM at batch={batch} (weights + KV + ~1 GB overhead) ===")
        header = "  context  | " + " | ".join(f"{lbl:>10s}" for lbl, _ in WEIGHT_BPP)
        L.append(header)
        L.append("  " + "-" * (len(header) - 2))
        for ctx in ctxs:
            cells = []
            for _, bpp in WEIGHT_BPP:
                cells.append(f"{human_bytes(total_vram(num_params, dims, bpp, ctx, batch)):>10s}")
            L.append(f"  {human_tokens(ctx):>7s}  | " + " | ".join(cells))
        L.append("")

        L.append(f"=== GPU compatibility — max context at batch={batch} ===")
        gpu_header = "  GPU".ljust(38) + "VRAM   " + " ".join(f"{lbl:>13s}" for lbl, _ in WEIGHT_BPP)
        L.append(gpu_header)
        L.append("  " + "-" * (len(gpu_header) - 2))
        model_max = dims["max_position_embeddings"]
        for name, vram_gb in GPUS:
            vram = vram_gb * 1024**3
            cells = []
            for _, bpp in WEIGHT_BPP:
                if not fits_at_min_context(num_params, bpp, vram):
                    cells.append("won't fit")
                else:
                    mc = max_context_for_gpu(num_params, dims, bpp, vram, batch)
                    cells.append(fmt_max_ctx(mc, model_max))
            L.append("  " + name.ljust(36) + f"{vram_gb:>3d} GB " +
                     " ".join(f"{c:>13s}" for c in cells))
        L.append("")

    train = num_params * 16  # bf16 weights + grads + Adam states (~16 B/param)
    L.append(f"=== Full Training (Adam, bf16): ~{human_bytes(train)} VRAM ===")
    L.append("LoRA/QLoRA can train this on a fraction (~10-30%) of that.")
    return "\n".join(L)


def render_markdown(model_id, info, config, dims, num_params, disk_total,
                    weight_size, weight_format, contexts, batch):
    """Markdown report — same content as render_text but in Markdown tables."""
    L = []
    L.append(f"# {info.get('modelId') or model_id}")
    L.append("")
    L.append(f"_Generated {dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} "
             f"by `analyze.py` — batch size {batch}._")
    L.append("")

    L.append("## Metadata")
    L.append("")
    L.append("| Field | Value |")
    L.append("| --- | --- |")
    L.append(f"| Author | {info.get('author', 'unknown')} |")
    L.append(f"| Pipeline | {info.get('pipeline_tag', 'n/a')} |")
    L.append(f"| Library | {info.get('library_name', 'n/a')} |")
    L.append(f"| License | {(info.get('cardData') or {}).get('license', 'n/a')} |")
    L.append(f"| Downloads (30d) | {info.get('downloads', 0):,} |")
    L.append(f"| Likes | {info.get('likes', 0):,} |")
    L.append("")

    if config:
        L.append("## Architecture")
        L.append("")
        L.append("```")
        L.extend(fmt_arch(config))
        L.append("```")
        L.append("")

    L.append("## Disk")
    L.append("")
    L.append("| | Size |")
    L.append("| --- | --- |")
    L.append(f"| Total repo | {human_bytes(disk_total)} |")
    fmt = f" ({weight_format})" if weight_format else ""
    L.append(f"| Weight files{fmt} | {human_bytes(weight_size)} |")
    L.append("")

    if not num_params:
        L.append("> **Could not estimate parameter count** — no config or weight files found.")
        return "\n".join(L) + "\n"

    L.append("## Parameters")
    L.append("")
    L.append(f"~**{num_params/1e9:.2f}B** ({num_params:,})")
    L.append("")

    if dims:
        kv = kv_per_token(dims)
        L.append("## KV Cache (FP16)")
        L.append("")
        L.append("| | Size |")
        L.append("| --- | --- |")
        L.append(f"| Per token | {human_bytes(kv)} |")
        L.append(f"| Per 1K tokens | {human_bytes(kv * 1024)} |")
        L.append(f"| Native max context | {dims['max_position_embeddings']:,} tokens |")
        L.append("")

        ctxs = usable_contexts(contexts, dims)
        L.append(f"## Total VRAM at batch={batch}")
        L.append("")
        L.append("Weights + KV cache + ~1 GB framework overhead.")
        L.append("")
        header = "| Context | " + " | ".join(lbl for lbl, _ in WEIGHT_BPP) + " |"
        sep = "| --- |" + " --- |" * len(WEIGHT_BPP)
        L.append(header)
        L.append(sep)
        for ctx in ctxs:
            cells = [human_bytes(total_vram(num_params, dims, bpp, ctx, batch))
                     for _, bpp in WEIGHT_BPP]
            L.append(f"| {human_tokens(ctx)} | " + " | ".join(cells) + " |")
        L.append("")

        L.append(f"## GPU Compatibility — max context at batch={batch}")
        L.append("")
        L.append('"won\'t fit" = weights + overhead alone exceed VRAM. '
                 '"X (full)" = the model\'s native max context fits.')
        L.append("")
        header = "| GPU | VRAM | " + " | ".join(lbl for lbl, _ in WEIGHT_BPP) + " |"
        sep = "| --- | --- |" + " --- |" * len(WEIGHT_BPP)
        L.append(header)
        L.append(sep)
        model_max = dims["max_position_embeddings"]
        for name, vram_gb in GPUS:
            vram = vram_gb * 1024**3
            cells = []
            for _, bpp in WEIGHT_BPP:
                if not fits_at_min_context(num_params, bpp, vram):
                    cells.append("won't fit")
                else:
                    cells.append(fmt_max_ctx(
                        max_context_for_gpu(num_params, dims, bpp, vram, batch),
                        model_max))
            L.append(f"| {name} | {vram_gb} GB | " + " | ".join(cells) + " |")
        L.append("")

    train = num_params * 16
    L.append("## Full Training (Adam, bf16)")
    L.append("")
    L.append(f"~**{human_bytes(train)}** of VRAM "
             "(weights + grads + optimizer states, ~16 bytes/param). "
             "LoRA/QLoRA needs ~10–30% of this.")
    L.append("")

    L.append("## Notes")
    L.append("")
    L.append("- VRAM numbers are first-order estimates. Real usage depends on the "
             "serving framework (vLLM, llama.cpp, transformers, TGI), KV-cache quantization, "
             "tensor/pipeline parallelism, and per-request scratch buffers.")
    L.append("- KV cache is assumed FP16; frameworks supporting FP8/INT8 KV cache will fit "
             "roughly 2-4× more context.")
    L.append("- Multi-GPU sharding (TP/PP) lets you run models that don't fit on a single card "
             "in this table.")
    return "\n".join(L) + "\n"


# ---------- PDF rendering ----------

# Palette
_PDF_PRIMARY = "#2563eb"
_PDF_ACCENT  = "#7c3aed"
_PDF_GOOD    = "#10b981"
_PDF_TEXT    = "#1f2937"
_PDF_MUTED   = "#6b7280"
_PDF_LIGHT   = "#f3f4f6"


def _import_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        import numpy as np
        return plt, PdfPages, np
    except ImportError:
        sys.exit("PDF output requires matplotlib. Install with:\n"
                 "    pip install matplotlib")


def _apply_pdf_style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": _PDF_PRIMARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": _PDF_MUTED,
        "axes.labelcolor": _PDF_TEXT,
        "xtick.color": _PDF_TEXT,
        "ytick.color": _PDF_TEXT,
        "text.color": _PDF_TEXT,
    })


def _section_title(fig, ax, title):
    """Draw a section title at the top of `ax` plus a thin rule below it,
    using figure coordinates so it doesn't depend on the axes' height."""
    bbox = ax.get_position()
    fig.text(bbox.x0, bbox.y1 + 0.005, title, fontsize=12,
             color=_PDF_PRIMARY, fontweight="bold", va="bottom")
    fig.add_artist(__import__("matplotlib").lines.Line2D(
        [bbox.x0, bbox.x1], [bbox.y1 + 0.002] * 2,
        color=_PDF_PRIMARY, lw=1.2))


def _draw_kv_block(ax, rows):
    ax.axis("off")
    n = len(rows)
    line_h = 1.0 / max(n, 1)
    for i, (k, v) in enumerate(rows):
        y = 1.0 - (i + 0.5) * line_h
        ax.text(0, y, k, fontsize=9, color=_PDF_MUTED, va="center",
                transform=ax.transAxes)
        ax.text(1, y, str(v), fontsize=10, ha="right", va="center",
                transform=ax.transAxes)


def _page_cover(pdf, plt, np, title, info, config, dims, num_params,
                disk_total, weight_size, weight_format, batch):
    fig = plt.figure(figsize=(8.5, 11))

    # Header band
    fig.text(0.5, 0.955, title, ha="center", va="top", fontsize=20,
             fontweight="bold")
    fig.text(0.5, 0.928, "Hardware Requirements Report", ha="center", va="top",
             fontsize=12, color=_PDF_MUTED)
    fig.text(0.5, 0.910,
             dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
             + f"   ·   batch size = {batch}",
             ha="center", va="top", fontsize=9, color=_PDF_MUTED)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.892, 0.892],
                              color=_PDF_PRIMARY, lw=2))

    # Metadata block (left)
    metadata = [
        ("Author",          info.get("author", "unknown")),
        ("Pipeline",        info.get("pipeline_tag", "n/a")),
        ("Library",         info.get("library_name", "n/a")),
        ("License",         (info.get("cardData") or {}).get("license", "n/a")),
        ("Downloads (30d)", f"{info.get('downloads', 0):,}"),
        ("Likes",           f"{info.get('likes', 0):,}"),
    ]
    ax_meta = fig.add_axes([0.07, 0.66, 0.40, 0.20])
    _draw_kv_block(ax_meta, metadata)
    _section_title(fig, ax_meta, "Metadata")

    # Quick facts (right)
    quick = [
        ("Parameters",
         f"~{num_params/1e9:.2f}B" if num_params else "unknown"),
        ("Native max context",
         f"{dims['max_position_embeddings']:,} tokens" if dims else "unknown"),
        ("Disk (total repo)", human_bytes(disk_total)),
        ("Weight files",
         f"{human_bytes(weight_size)} ({weight_format or 'unknown'})"),
        ("KV cache / token",
         human_bytes(kv_per_token(dims)) if dims else "n/a"),
        ("Full-train VRAM",
         human_bytes(num_params * 16) if num_params else "n/a"),
    ]
    ax_quick = fig.add_axes([0.53, 0.66, 0.40, 0.20])
    _draw_kv_block(ax_quick, quick)
    _section_title(fig, ax_quick, "Quick Facts")

    # Architecture
    if config:
        ax_arch = fig.add_axes([0.07, 0.06, 0.86, 0.55])
        ax_arch.axis("off")
        text = "\n".join(fmt_arch(config))
        ax_arch.text(0, 1.0, text, fontfamily="monospace", fontsize=8,
                     verticalalignment="top", transform=ax_arch.transAxes)
        _section_title(fig, ax_arch, "Architecture")

    pdf.savefig(fig)
    plt.close(fig)


def _page_vram(pdf, plt, np, title, num_params, dims, contexts, batch):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.5, 0.955, title, ha="center", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.932, f"Total VRAM — weights + KV cache + ~1 GB overhead "
             f"(batch={batch})",
             ha="center", fontsize=10, color=_PDF_MUTED)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.915, 0.915],
                              color=_PDF_PRIMARY, lw=2))

    # Bar chart
    ax = fig.add_axes([0.10, 0.50, 0.85, 0.38])
    n_ctx = len(contexts)
    n_prec = len(WEIGHT_BPP)
    width = 0.8 / n_prec
    x = np.arange(n_ctx)
    colors = [_PDF_PRIMARY, _PDF_ACCENT, _PDF_GOOD]
    for i, (label, bpp) in enumerate(WEIGHT_BPP):
        vals = [total_vram(num_params, dims, bpp, c, batch) / 1024**3
                for c in contexts]
        offset = (i - (n_prec - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label,
                      color=colors[i % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([human_tokens(c) for c in contexts])
    ax.set_xlabel("Context length")
    ax.set_ylabel("VRAM (GB)")
    ax.set_title("Total VRAM by precision and context length", loc="left",
                 pad=12)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle=":", color="#dddddd", zorder=0)
    ax.set_axisbelow(True)

    # Data table below
    ax_t = fig.add_axes([0.10, 0.08, 0.85, 0.32])
    ax_t.axis("off")
    headers = ["Context"] + [lbl for lbl, _ in WEIGHT_BPP]
    rows = []
    for c in contexts:
        row = [human_tokens(c)]
        for _, bpp in WEIGHT_BPP:
            row.append(human_bytes(total_vram(num_params, dims, bpp, c, batch)))
        rows.append(row)
    tbl = ax_t.table(cellText=rows, colLabels=headers,
                     loc="center", cellLoc="center", bbox=[0, 0, 1, 0.95],
                     colColours=[_PDF_LIGHT] * len(headers))
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        if r == 0:
            cell.set_text_props(weight="bold", color=_PDF_TEXT)
    _section_title(fig, ax_t, "Memory at each configuration")

    pdf.savefig(fig)
    plt.close(fig)


def _page_gpu(pdf, plt, np, title, num_params, dims, batch):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.5, 0.955, title, ha="center", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.932, f"GPU compatibility — max context that fits "
             f"(batch={batch})",
             ha="center", fontsize=10, color=_PDF_MUTED)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.915, 0.915],
                              color=_PDF_PRIMARY, lw=2))

    ax = fig.add_axes([0.30, 0.08, 0.62, 0.82])
    n_gpu = len(GPUS)
    n_prec = len(WEIGHT_BPP)
    matrix = np.zeros((n_gpu, n_prec))
    labels = [["" for _ in range(n_prec)] for _ in range(n_gpu)]
    model_max = dims["max_position_embeddings"]

    for i, (name, vram_gb) in enumerate(GPUS):
        vram = vram_gb * 1024**3
        for j, (lbl, bpp) in enumerate(WEIGHT_BPP):
            if not fits_at_min_context(num_params, bpp, vram):
                matrix[i, j] = -1
                labels[i][j] = "won't fit"
            else:
                mc = max_context_for_gpu(num_params, dims, bpp, vram, batch)
                ratio = min(mc, model_max) / model_max if model_max else 0
                matrix[i, j] = ratio
                if mc >= model_max:
                    labels[i][j] = f"{human_tokens(model_max)} (full)"
                else:
                    labels[i][j] = human_tokens(mc)

    # Custom colormap: red for "won't fit" (-1), red→yellow→green for 0..1
    from matplotlib.colors import ListedColormap
    cmap = plt.cm.RdYlGn
    display = np.where(matrix < 0, 0, matrix)
    im = ax.imshow(display, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    # Draw "won't fit" cells in a flat dark red
    for i in range(n_gpu):
        for j in range(n_prec):
            if matrix[i, j] < 0:
                ax.add_patch(__import__("matplotlib").patches.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1, color="#fecaca", zorder=1))

    for i in range(n_gpu):
        for j in range(n_prec):
            v = matrix[i, j]
            if v < 0:                # won't-fit (pink)
                color = "#991b1b"
            elif v >= 0.65:          # dark green — needs white text
                color = "white"
            else:                    # yellow/orange — dark text
                color = "#1f2937"
            ax.text(j, i, labels[i][j], ha="center", va="center",
                    fontsize=8, color=color, zorder=2)

    ax.set_xticks(range(n_prec))
    ax.set_xticklabels([lbl for lbl, _ in WEIGHT_BPP], fontsize=10)
    ax.set_yticks(range(n_gpu))
    ax.set_yticklabels([f"{name}   {vram} GB" for name, vram in GPUS],
                       fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(-0.5, n_prec - 0.5)
    ax.set_ylim(n_gpu - 0.5, -0.5)

    # Caption
    fig.text(0.07, 0.04,
             "Green: model's full native context fits.   "
             "Yellow→Red: only a partial context fits.   "
             "Pink \"won't fit\": weights alone exceed VRAM.",
             fontsize=8, color=_PDF_MUTED)

    pdf.savefig(fig)
    plt.close(fig)


def render_pdf(path, model_id, info, config, dims, num_params, disk_total,
               weight_size, weight_format, contexts, batch):
    plt, PdfPages, np = _import_mpl()
    _apply_pdf_style(plt)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    title = info.get("modelId") or model_id

    with PdfPages(path) as pdf:
        _page_cover(pdf, plt, np, title, info, config, dims, num_params,
                    disk_total, weight_size, weight_format, batch)
        if num_params and dims:
            ctxs = usable_contexts(contexts, dims)
            _page_vram(pdf, plt, np, title, num_params, dims, ctxs, batch)
            _page_gpu(pdf, plt, np, title, num_params, dims, batch)

        # PDF metadata
        d = pdf.infodict()
        d["Title"] = f"{title} — Hardware Requirements"
        d["Author"] = "model-testing/analyze.py"
        d["CreationDate"] = dt.datetime.utcnow()


# ---------- Postgres write-back ----------

DEFAULT_DB_URL = "postgresql://model_testing:model_testing@localhost:5432/model_testing"

# Columns updated on each upsert. Keep in sync with schema.sql.
_MODEL_UPDATE_COLS = (
    "author", "pipeline_tag", "library_name", "license", "downloads", "likes",
    "disk_total_bytes", "weight_size_bytes", "weight_format", "num_params",
    "params_overridden", "model_type", "hidden_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "head_dim",
    "max_position_embeddings", "torch_dtype", "config_json", "info_json",
)


def _import_psycopg():
    try:
        import psycopg
        from psycopg.types.json import Json
        return psycopg, Json
    except ImportError:
        sys.exit("Postgres write-back requires psycopg. Install with:\n"
                 "    pip install 'psycopg[binary]'")


def write_to_db(dsn, model_id, info, config, dims, num_params, disk_total,
                weight_size, weight_format, contexts, batch, params_overridden):
    psycopg, Json = _import_psycopg()
    license_ = (info.get("cardData") or {}).get("license")

    model_row = {
        "model_id": model_id,
        "author": info.get("author"),
        "pipeline_tag": info.get("pipeline_tag"),
        "library_name": info.get("library_name"),
        "license": license_,
        "downloads": info.get("downloads"),
        "likes": info.get("likes"),
        "disk_total_bytes": disk_total or None,
        "weight_size_bytes": weight_size or None,
        "weight_format": weight_format,
        "num_params": num_params,
        "params_overridden": params_overridden,
        "model_type": find_first(config or {}, "model_type"),
        "hidden_size": (dims or {}).get("hidden_size"),
        "num_hidden_layers": (dims or {}).get("num_hidden_layers"),
        "num_attention_heads": (dims or {}).get("num_attention_heads"),
        "num_key_value_heads": (dims or {}).get("num_key_value_heads"),
        "head_dim": (dims or {}).get("head_dim"),
        "max_position_embeddings": (dims or {}).get("max_position_embeddings"),
        "torch_dtype": find_first(config or {}, "torch_dtype"),
        "config_json": Json(config) if config else None,
        "info_json": Json(info),
    }

    cols = ["model_id"] + list(_MODEL_UPDATE_COLS)
    placeholders = ", ".join(["%s"] * len(cols))
    update_set = ", ".join(f"{c} = EXCLUDED.{c}" for c in _MODEL_UPDATE_COLS)
    upsert = (
        f"INSERT INTO models ({', '.join(cols)}, analyzed_at) "
        f"VALUES ({placeholders}, NOW()) "
        f"ON CONFLICT (model_id) DO UPDATE SET {update_set}, analyzed_at = NOW()"
    )

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(upsert, [model_row[c] for c in cols])

            # Per-batch tables: replace rows for this (model, batch).
            cur.execute(
                "DELETE FROM vram_matrix WHERE model_id = %s AND batch = %s",
                (model_id, batch))
            cur.execute(
                "DELETE FROM gpu_compatibility WHERE model_id = %s AND batch = %s",
                (model_id, batch))

            if dims and num_params:
                ctxs = usable_contexts(contexts, dims)
                vram_rows = [
                    (model_id, lbl, c, batch,
                     int(total_vram(num_params, dims, bpp, c, batch)))
                    for c in ctxs
                    for lbl, bpp in WEIGHT_BPP
                ]
                cur.executemany(
                    "INSERT INTO vram_matrix "
                    "(model_id, precision, context, batch, vram_bytes) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    vram_rows)

                model_max = dims["max_position_embeddings"]
                gpu_rows = []
                for name, vram_gb in GPUS:
                    vram = vram_gb * 1024**3
                    for lbl, bpp in WEIGHT_BPP:
                        if not fits_at_min_context(num_params, bpp, vram):
                            gpu_rows.append((model_id, name, vram_gb, lbl, batch,
                                              False, 0, False))
                        else:
                            mc = max_context_for_gpu(num_params, dims, bpp, vram, batch)
                            gpu_rows.append((model_id, name, vram_gb, lbl, batch,
                                              True, min(mc, model_max),
                                              mc >= model_max))
                cur.executemany(
                    "INSERT INTO gpu_compatibility "
                    "(model_id, gpu_name, gpu_vram_gb, precision, batch, "
                    "fits, max_context, fits_full) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    gpu_rows)
        conn.commit()


# ---------- main ----------

def analyze(model_id, contexts, batch, params_override, md_path, pdf_path,
            db_dsn=None):
    print(f"Fetching {model_id}...\n")
    info = fetch_json(f"{HF_API}/{model_id}")
    config = fetch_config(model_id)
    tree = fetch_tree(model_id)

    disk_total = sum(tree.values())
    weight_size, weight_format = pick_weight_format(tree)
    num_params = params_override or estimate_params(config, weight_size)
    dims = architecture_dims(config)

    text = render_text(model_id, info, config, dims, num_params,
                       disk_total, weight_size, weight_format, contexts, batch)
    print(text)

    if md_path:
        md = render_markdown(model_id, info, config, dims, num_params,
                             disk_total, weight_size, weight_format,
                             contexts, batch)
        os.makedirs(os.path.dirname(md_path) or ".", exist_ok=True)
        with open(md_path, "w") as f:
            f.write(md)
        print(f"\nMarkdown report: {md_path}")

    if pdf_path:
        render_pdf(pdf_path, model_id, info, config, dims, num_params,
                   disk_total, weight_size, weight_format, contexts, batch)
        print(f"PDF report:      {pdf_path}")

    if db_dsn:
        write_to_db(db_dsn, model_id, info, config, dims, num_params,
                    disk_total, weight_size, weight_format, contexts, batch,
                    params_overridden=params_override is not None)
        print(f"Saved to Postgres ({db_dsn.split('@')[-1]})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_id", help="HuggingFace model ID, e.g. meta-llama/Llama-3.1-8B")
    p.add_argument("-r", "--report", action="store_true",
                   help="Write both Markdown and PDF reports to "
                        "<report-dir>/<model>.{md,pdf}")
    p.add_argument("--report-dir", default="reports",
                   help="Directory for --report output (default: reports)")
    p.add_argument("-o", "--out", action="append", default=[],
                   help="Write a report to this exact path. Format inferred from "
                        "extension: .md = Markdown, .pdf = PDF. Pass twice to "
                        "write both.")
    p.add_argument("--batch", type=int, default=1,
                   help="Batch size for VRAM math (default: 1)")
    p.add_argument("--contexts",
                   help="Comma-separated context lengths to evaluate "
                        "(default: 2048,8192,32768,131072). Accepts 2K, 32K, etc.")
    p.add_argument("--params",
                   help="Override parameter count, e.g. '7B', '500M', '5.4e9'. "
                        "Useful when the config under-declares dtype.")
    p.add_argument("--db", nargs="?", const="__env__",
                   help="Write results to Postgres. With no value, uses "
                        "$DATABASE_URL or the Docker-compose default. "
                        "Pass a full DSN to override.")
    args = p.parse_args()

    if args.contexts:
        contexts = tuple(parse_param_count(c) for c in args.contexts.split(","))
    else:
        contexts = DEFAULT_CONTEXTS

    params_override = parse_param_count(args.params) if args.params else None

    md_path = pdf_path = None
    for path in args.out:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            pdf_path = path
        elif ext in (".md", ".markdown", ".txt", ""):
            md_path = path
        else:
            sys.exit(f"Unrecognized report extension: {ext} (expected .md or .pdf)")
    if args.report:
        base = os.path.join(args.report_dir, slugify(args.model_id))
        md_path = md_path or base + ".md"
        pdf_path = pdf_path or base + ".pdf"

    db_dsn = None
    if args.db:
        db_dsn = (os.environ.get("DATABASE_URL", DEFAULT_DB_URL)
                  if args.db == "__env__" else args.db)

    try:
        analyze(args.model_id, contexts, args.batch, params_override,
                md_path, pdf_path, db_dsn=db_dsn)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code} for {args.model_id}: {e.reason}", file=sys.stderr)
        if e.code in (401, 403):
            print("This model may be gated. Set HF_TOKEN to a token with access.",
                  file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"Network error: {e.reason}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
