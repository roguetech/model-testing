"""Streamlit dashboard for model-testing.

Run with:
    streamlit run dashboard.py

Reads from the Postgres URL in $DATABASE_URL or the docker-compose default.
"""

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from contextlib import contextmanager

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg
import streamlit as st

from analyze import render_pdf, slugify


DEFAULT_DSN = "postgresql://model_testing:model_testing@localhost:5432/model_testing"
DSN = os.environ.get("DATABASE_URL", DEFAULT_DSN)


# ---------- db ----------

@st.cache_resource
def conn_pool():
    return psycopg.connect(DSN, autocommit=True)


@contextmanager
def cursor():
    with conn_pool().cursor(row_factory=psycopg.rows.dict_row) as cur:
        yield cur


def query(sql, params=()):
    with cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


@st.cache_data(ttl=30)
def load_models():
    return pd.DataFrame(query("SELECT * FROM models ORDER BY likes DESC NULLS LAST"))


@st.cache_data(ttl=30)
def available_batches():
    rows = query("SELECT DISTINCT batch FROM gpu_compatibility ORDER BY batch")
    return [r["batch"] for r in rows]


@st.cache_data(ttl=30)
def available_gpus(batch):
    rows = query(
        "SELECT DISTINCT gpu_name, gpu_vram_gb FROM gpu_compatibility "
        "WHERE batch = %s ORDER BY gpu_vram_gb",
        (batch,))
    return [(r["gpu_name"], r["gpu_vram_gb"]) for r in rows]


@st.cache_data(ttl=30)
def models_fitting(gpu_name, precision, mode, batch):
    """mode: 'any' = weights+overhead fit; 'full' = full native context fits."""
    fits_clause = "fits_full = TRUE" if mode == "full" else "fits = TRUE"
    rows = query(
        "SELECT model_id FROM gpu_compatibility "
        f"WHERE gpu_name = %s AND precision = %s AND batch = %s AND {fits_clause}",
        (gpu_name, precision, batch))
    return {r["model_id"] for r in rows}


@st.cache_data(ttl=30)
def model_detail(model_id, batch):
    [m] = query("SELECT * FROM models WHERE model_id = %s", (model_id,))
    vram = pd.DataFrame(query(
        "SELECT precision, context, vram_bytes FROM vram_matrix "
        "WHERE model_id = %s AND batch = %s ORDER BY context, precision",
        (model_id, batch)))
    gpu = pd.DataFrame(query(
        "SELECT gpu_name, gpu_vram_gb, precision, fits, max_context, fits_full "
        "FROM gpu_compatibility WHERE model_id = %s AND batch = %s "
        "ORDER BY gpu_vram_gb, precision",
        (model_id, batch)))
    return m, vram, gpu


# ---------- "what's new on the Hub" ----------

@st.cache_data(ttl=30)
def last_run_at():
    rows = query("SELECT MAX(analyzed_at) AS t FROM models")
    return rows[0]["t"] if rows else None


@st.cache_data(ttl=30)
def already_in_db():
    return {r["model_id"] for r in query("SELECT model_id FROM models")}


@st.cache_data(ttl=300)
def fetch_recent_text_gen_models(limit=100):
    """Top-N most-recently-created text-generation models on the Hub."""
    headers = {"User-Agent": "model-testing/0.1"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    url = ("https://huggingface.co/api/models"
           f"?sort=createdAt&direction=-1&limit={limit}"
           "&filter=text-generation&full=false")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


def _parse_hf_ts(s):
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


# ---------- run analyze.py ----------

def run_analysis(model_id, batch, params_override, save_pdf_report):
    """Shell out to analyze.py with --db so the dashboard sees the new rows."""
    cmd = [sys.executable, "analyze.py", model_id,
           "--db", "--batch", str(batch)]
    if params_override:
        cmd += ["--params", params_override]
    if save_pdf_report:
        cmd += ["--report"]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180)


# ---------- PDF export from cached DB rows ----------

@st.cache_data(ttl=600)
def pdf_bytes_for(model_id, batch):
    """Render the 3-page PDF report from data already in Postgres."""
    rows = query("SELECT * FROM models WHERE model_id = %s", (model_id,))
    if not rows:
        return None
    m = rows[0]

    dims = None
    if m.get("hidden_size") and m.get("num_hidden_layers") and m.get("num_attention_heads"):
        dims = {
            "hidden_size": m["hidden_size"],
            "num_hidden_layers": m["num_hidden_layers"],
            "num_attention_heads": m["num_attention_heads"],
            "num_key_value_heads": m["num_key_value_heads"] or m["num_attention_heads"],
            "head_dim": m["head_dim"] or (m["hidden_size"] // m["num_attention_heads"]),
            "max_position_embeddings": m["max_position_embeddings"] or 4096,
        }

    ctx_rows = query(
        "SELECT DISTINCT context FROM vram_matrix "
        "WHERE model_id = %s AND batch = %s ORDER BY context",
        (model_id, batch))
    contexts = tuple(r["context"] for r in ctx_rows) or (2048, 8192, 32768, 131072)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        path = tmp.name
    try:
        render_pdf(
            path, model_id,
            m["info_json"] or {}, m["config_json"], dims, m["num_params"],
            m["disk_total_bytes"] or 0,
            m["weight_size_bytes"] or 0,
            m["weight_format"], contexts, batch,
        )
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------- formatting ----------

def human_bytes(n):
    if n is None:
        return "—"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"


def human_tokens(n):
    if n is None or n <= 0:
        return "—"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    if n >= 1024:
        return f"{n / 1024:.1f}K"
    return str(n)


def human_params(n):
    if n is None:
        return "—"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    return f"{n:,}"


# ---------- charts ----------

def vram_chart(vram_df):
    if vram_df.empty:
        return None
    pivot = vram_df.copy()
    pivot["VRAM (GB)"] = pivot["vram_bytes"] / 1024**3
    pivot["Context"] = pivot["context"].apply(human_tokens)
    fig = px.bar(
        pivot, x="Context", y="VRAM (GB)", color="precision", barmode="group",
        text=pivot["VRAM (GB)"].round(1),
        color_discrete_map={"FP16/BF16": "#2563eb", "INT8": "#7c3aed", "INT4": "#10b981"},
        category_orders={"Context": [human_tokens(c) for c in sorted(vram_df["context"].unique())],
                         "precision": ["FP16/BF16", "INT8", "INT4"]},
    )
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        legend_title=None, height=360,
        yaxis_title="VRAM (GB)", xaxis_title="Context length",
    )
    return fig


def gpu_heatmap(gpu_df, native_max):
    if gpu_df.empty or not native_max:
        return None
    precs = ["FP16/BF16", "INT8", "INT4"]
    gpus = gpu_df.drop_duplicates(["gpu_name", "gpu_vram_gb"]) \
                 .sort_values("gpu_vram_gb")[["gpu_name", "gpu_vram_gb"]] \
                 .values.tolist()
    z, text, hover = [], [], []
    for name, vram_gb in gpus:
        z_row, t_row, h_row = [], [], []
        for prec in precs:
            sub = gpu_df[(gpu_df.gpu_name == name) & (gpu_df.precision == prec)]
            if sub.empty:
                z_row.append(None); t_row.append(""); h_row.append("")
                continue
            r = sub.iloc[0]
            if not r["fits"]:
                z_row.append(0)
                t_row.append("won't fit")
                h_row.append(f"{name} ({vram_gb} GB) · {prec}<br>weights exceed VRAM")
            elif r["fits_full"]:
                z_row.append(2)
                t_row.append(f"{human_tokens(native_max)} (full)")
                h_row.append(f"{name} ({vram_gb} GB) · {prec}<br>full {native_max:,} tokens")
            else:
                z_row.append(1)
                t_row.append(human_tokens(int(r["max_context"])))
                h_row.append(
                    f"{name} ({vram_gb} GB) · {prec}<br>"
                    f"max {int(r['max_context']):,} tokens "
                    f"({100*r['max_context']/native_max:.0f}% of native)")
        z.append(z_row); text.append(t_row); hover.append(h_row)

    fig = go.Figure(go.Heatmap(
        z=z, x=precs, y=[f"{n} · {v} GB" for n, v in gpus],
        text=text, texttemplate="%{text}",
        textfont=dict(color="white", size=11),
        hoverinfo="text", hovertext=hover,
        zmin=0, zmax=2,
        colorscale=[
            [0.00, "#fecaca"], [0.33, "#fecaca"],   # 0 = won't fit
            [0.34, "#fbbf24"], [0.66, "#fbbf24"],   # 1 = partial
            [0.67, "#16a34a"], [1.00, "#16a34a"],   # 2 = full
        ],
        showscale=False,
    ))
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=max(320, 32 * len(gpus)),
        yaxis=dict(autorange="reversed"),
    )
    return fig


# ---------- pages ----------

def render_new_models_section():
    last_t = last_run_at()
    label = "🆕  New foundation models on HuggingFace"
    if last_t:
        label += f" since {last_t.strftime('%Y-%m-%d %H:%M UTC')}"
    with st.expander(label, expanded=False):
        cols = st.columns([1, 1, 1, 2])
        only_since_last = cols[0].checkbox(
            "Only since last run", value=bool(last_t), disabled=not last_t)
        min_likes = cols[1].number_input("Min likes", min_value=0, value=5, step=1)
        hide_existing = cols[2].checkbox("Hide already analyzed", value=True)
        if cols[3].button("🔄 Refresh from HuggingFace"):
            fetch_recent_text_gen_models.clear()

        try:
            models = fetch_recent_text_gen_models()
        except (urllib.error.URLError, urllib.error.HTTPError) as e:
            st.error(f"Couldn't fetch from HuggingFace: {e}")
            return

        existing = already_in_db()
        rows = []
        for m in models:
            mid = m.get("id") or m.get("modelId")
            if not mid:
                continue
            likes = m.get("likes") or 0
            if likes < int(min_likes):
                continue
            if hide_existing and mid in existing:
                continue
            created = _parse_hf_ts(m.get("createdAt"))
            if only_since_last and last_t and created and created <= last_t:
                continue
            rows.append({
                "Model": mid,
                "Author": m.get("author") or mid.split("/")[0],
                "Created": created.strftime("%Y-%m-%d") if created else "",
                "Downloads (30d)": m.get("downloads") or 0,
                "Likes": likes,
                "In DB": "✓" if mid in existing else "",
            })

        if not rows:
            st.info("No models match the filter. Try lowering 'Min likes' or "
                    "unchecking 'Only since last run'.")
            return

        df_new = pd.DataFrame(rows)
        st.caption(f"{len(df_new)} candidate model(s)")
        sel = st.dataframe(
            df_new, use_container_width=True, hide_index=True, height=320,
            on_select="rerun", selection_mode="single-row",
        )

        picked_ids = [df_new.iloc[i]["Model"]
                      for i in sel.selection.rows] if sel and sel.selection.rows else []
        if picked_ids:
            picked = picked_ids[0]
            ac = st.columns([4, 1])
            ac[0].write(f"Selected: **`{picked}`**")
            if ac[1].button("Analyze selected", type="primary",
                            key="analyze_new_selected"):
                with st.spinner(f"Analyzing {picked}..."):
                    result = run_analysis(picked, 1, None, False)
                if result.returncode == 0:
                    st.success(f"Analyzed `{picked}`.")
                    st.cache_data.clear()
                    st.rerun()
                else:
                    st.error(f"`analyze.py` exited with code {result.returncode}")
                    with st.expander("stderr / stdout"):
                        if result.stderr.strip(): st.code(result.stderr)
                        if result.stdout.strip(): st.code(result.stdout)


def render_analyze_form():
    with st.expander("➕  Analyze a model", expanded=False):
        with st.form("analyze_form", clear_on_submit=False):
            cols = st.columns([3, 1, 1, 1])
            model_id = cols[0].text_input(
                "HuggingFace model ID",
                placeholder="meta-llama/Llama-3.1-8B")
            batch = cols[1].number_input("Batch", min_value=1, max_value=128, value=1)
            params = cols[2].text_input("Params override",
                                        placeholder="e.g. 5B (optional)")
            save_pdf = cols[3].checkbox("Save PDF to reports/", value=False)
            submitted = st.form_submit_button("Analyze", type="primary")

        if submitted:
            if not model_id.strip():
                st.warning("Enter a model ID first.")
                return
            with st.spinner(f"Analyzing {model_id} (this may take ~10–30s)..."):
                result = run_analysis(model_id.strip(), int(batch),
                                      params.strip() or None, save_pdf)
            if result.returncode == 0:
                st.success(f"Analyzed `{model_id}`. Refresh the table below "
                           "to see the new row.")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(f"`analyze.py` exited with code {result.returncode}")
                with st.expander("stderr / stdout"):
                    if result.stderr.strip():
                        st.code(result.stderr)
                    if result.stdout.strip():
                        st.code(result.stdout)

def render_filters(df):
    with st.sidebar:
        st.header("Filters")
        search = st.text_input("Model ID contains")

        param_min, param_max = 0.0, 1500.0
        if df["num_params"].notna().any():
            param_max = float(df["num_params"].dropna().max() / 1e9)
            param_max = max(param_max, 1.0)
        params_range = st.slider(
            "Parameters (B)", 0.0, round(param_max + 1, 1),
            (0.0, round(param_max + 1, 1)), step=0.1)

        licenses = sorted(df["license"].dropna().unique().tolist())
        sel_licenses = st.multiselect("License", licenses)

        pipelines = sorted(df["pipeline_tag"].dropna().unique().tolist())
        sel_pipelines = st.multiselect("Pipeline", pipelines)

        st.divider()
        st.subheader("Batch size")
        batches = available_batches() or [1]
        batch = st.selectbox("Batch", batches, index=0)

        st.divider()
        st.subheader("GPU compatibility")
        gpus = [f"{n} · {v} GB" for n, v in available_gpus(batch)]
        gpu_pick = st.selectbox("Show only models that fit on", ["(any)"] + gpus)
        gpu_precision = st.selectbox(
            "at precision", ["FP16/BF16", "INT8", "INT4"], index=0)
        gpu_mode = st.radio(
            "Fit level",
            ["any (weights fit)", "full (native context fits)"],
            index=0, horizontal=False)
        return dict(
            search=search, params_range=params_range,
            licenses=sel_licenses, pipelines=sel_pipelines,
            batch=batch,
            gpu_pick=gpu_pick, gpu_precision=gpu_precision,
            gpu_mode="full" if gpu_mode.startswith("full") else "any",
        )


def apply_filters(df, f):
    out = df.copy()
    if f["search"]:
        out = out[out["model_id"].str.contains(f["search"], case=False, na=False)]
    lo, hi = f["params_range"]
    if f["params_range"] != (0.0, max(out["num_params"].max() / 1e9 if not out.empty else 1, 1.0)):
        lo_b, hi_b = lo * 1e9, hi * 1e9
        out = out[
            out["num_params"].isna() |
            ((out["num_params"] >= lo_b) & (out["num_params"] <= hi_b))]
    if f["licenses"]:
        out = out[out["license"].isin(f["licenses"])]
    if f["pipelines"]:
        out = out[out["pipeline_tag"].isin(f["pipelines"])]
    if f["gpu_pick"] != "(any)":
        gpu_name = f["gpu_pick"].split(" · ")[0]
        ok = models_fitting(gpu_name, f["gpu_precision"], f["gpu_mode"], f["batch"])
        out = out[out["model_id"].isin(ok)]
    return out


def render_table(filtered):
    display = filtered.copy()
    display["params"] = display["num_params"].apply(human_params)
    display["disk"] = display["weight_size_bytes"].apply(human_bytes)
    display["context"] = display["max_position_embeddings"].apply(
        lambda v: f"{int(v):,}" if pd.notna(v) else "—")
    cols = [
        "model_id", "params", "context", "model_type",
        "license", "pipeline_tag", "disk", "downloads", "likes",
    ]
    st.dataframe(
        display[cols].rename(columns={
            "model_id": "Model", "params": "Params",
            "context": "Native ctx", "model_type": "Type",
            "license": "License", "pipeline_tag": "Pipeline",
            "disk": "Weights", "downloads": "Downloads (30d)",
            "likes": "Likes",
        }),
        use_container_width=True, hide_index=True, height=380,
    )


def render_detail(model_id, batch):
    m, vram_df, gpu_df = model_detail(model_id, batch)

    header = st.columns([5, 1])
    header[0].subheader(m["model_id"])
    pdf = pdf_bytes_for(model_id, batch)
    if pdf:
        header[1].download_button(
            "📄 Export PDF",
            data=pdf,
            file_name=f"{slugify(model_id)}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    cols = st.columns(4)
    cols[0].metric("Parameters", human_params(m["num_params"]))
    cols[1].metric("Native context",
                   f"{int(m['max_position_embeddings']):,}"
                   if m["max_position_embeddings"] else "—")
    cols[2].metric("Weight files", human_bytes(m["weight_size_bytes"]))
    cols[3].metric("License", m["license"] or "—")

    info_cols = st.columns(3)
    info_cols[0].caption(f"Author · **{m['author'] or '—'}**")
    info_cols[1].caption(f"Pipeline · **{m['pipeline_tag'] or '—'}**")
    info_cols[2].caption(f"Library · **{m['library_name'] or '—'}**")

    if not vram_df.empty:
        st.markdown("##### Total VRAM (weights + KV cache + ~1 GB overhead)")
        st.plotly_chart(vram_chart(vram_df), use_container_width=True)

    if not gpu_df.empty:
        st.markdown("##### GPU compatibility — max context that fits")
        st.plotly_chart(
            gpu_heatmap(gpu_df, m["max_position_embeddings"]),
            use_container_width=True)

    with st.expander("Raw model row"):
        st.json({k: v for k, v in m.items()
                 if k not in ("config_json", "info_json")})
    with st.expander("HuggingFace config.json"):
        st.json(m["config_json"] or {})


# ---------- main ----------

def main():
    st.set_page_config(page_title="Model Hardware Dashboard",
                       page_icon="🧮", layout="wide")
    st.title("Model Hardware Dashboard")
    st.caption(
        f"Backed by Postgres at `{DSN.split('@')[-1]}`. "
        "Populate from the form below or with `python analyze.py <model_id> --db`.")

    render_analyze_form()
    render_new_models_section()

    try:
        df = load_models()
    except Exception as e:
        st.error(f"Couldn't reach the database at {DSN}\n\n{e}")
        st.info("Start it with `./containerd.sh up` and analyze a model with "
                "the form above (or `python analyze.py <id> --db` from the shell).")
        return

    if df.empty:
        st.warning("No models in the database yet — analyze one above to get started.")
        return

    f = render_filters(df)
    filtered = apply_filters(df, f)

    top = st.columns(4)
    top[0].metric("Models", len(filtered))
    top[1].metric("Total params (B)",
                  f"{(filtered['num_params'].fillna(0).sum() / 1e9):,.1f}")
    top[2].metric("Median params",
                  human_params(filtered["num_params"].median())
                  if filtered["num_params"].notna().any() else "—")
    top[3].metric("Latest analysis",
                  filtered["analyzed_at"].max().strftime("%Y-%m-%d %H:%M")
                  if not filtered.empty else "—")

    render_table(filtered)

    st.divider()
    if filtered.empty:
        st.info("No models match the current filters.")
        return

    selected = st.selectbox(
        "Inspect a model", filtered["model_id"].tolist(), key="detail_pick")
    if selected:
        render_detail(selected, f["batch"])


if __name__ == "__main__":
    main()
