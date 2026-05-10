-- Schema for model-testing analyzer outputs.

CREATE TABLE IF NOT EXISTS models (
    model_id                  TEXT PRIMARY KEY,
    author                    TEXT,
    pipeline_tag              TEXT,
    library_name              TEXT,
    license                   TEXT,
    downloads                 BIGINT,
    likes                     BIGINT,

    disk_total_bytes          BIGINT,
    weight_size_bytes         BIGINT,
    weight_format             TEXT,
    num_params                BIGINT,
    params_overridden         BOOLEAN NOT NULL DEFAULT FALSE,

    -- Architecture (autoregressive tower; multimodal models pull from text_config).
    model_type                TEXT,
    hidden_size               INTEGER,
    num_hidden_layers         INTEGER,
    num_attention_heads       INTEGER,
    num_key_value_heads       INTEGER,
    head_dim                  INTEGER,
    max_position_embeddings   INTEGER,
    torch_dtype               TEXT,

    config_json               JSONB,
    info_json                 JSONB,

    analyzed_at               TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_models_params   ON models (num_params);
CREATE INDEX IF NOT EXISTS idx_models_license  ON models (license);
CREATE INDEX IF NOT EXISTS idx_models_pipeline ON models (pipeline_tag);

-- Total VRAM (bytes) at each (precision, context, batch) configuration.
CREATE TABLE IF NOT EXISTS vram_matrix (
    model_id     TEXT NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
    precision    TEXT NOT NULL,
    context      INTEGER NOT NULL,
    batch        INTEGER NOT NULL,
    vram_bytes   BIGINT NOT NULL,
    PRIMARY KEY (model_id, precision, context, batch)
);

-- Per-(GPU, precision, batch) rollup. fits=false means the weights alone
-- exceed the GPU's VRAM. max_context is the longest context that fits.
CREATE TABLE IF NOT EXISTS gpu_compatibility (
    model_id      TEXT NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
    gpu_name      TEXT NOT NULL,
    gpu_vram_gb   INTEGER NOT NULL,
    precision     TEXT NOT NULL,
    batch         INTEGER NOT NULL,
    fits          BOOLEAN NOT NULL,
    max_context   INTEGER NOT NULL,
    fits_full     BOOLEAN NOT NULL,
    PRIMARY KEY (model_id, gpu_name, precision, batch)
);

CREATE INDEX IF NOT EXISTS idx_gpu_full ON gpu_compatibility (gpu_name, precision, fits_full);
CREATE INDEX IF NOT EXISTS idx_gpu_fits ON gpu_compatibility (gpu_name, precision, fits);
