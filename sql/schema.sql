-- WorldQuant BRAIN Hybrid Alpha-Mining Pipeline (PostgreSQL 16)
-- Includes FIX-07 (normalized tables, lineage, polling resume, partial unique index)
-- Includes FIX-10 (blueprint template_family, normalized error_memory, per-track bandit_state)
-- Includes Item 5 (powerpool_themes + gateway_state)

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT NOT NULL,
    region TEXT NOT NULL,
    delay INTEGER NOT NULL,
    universe TEXT NOT NULL,
    name TEXT,
    category TEXT,
    coverage DOUBLE PRECISION,
    alpha_count INTEGER DEFAULT 0,
    user_count INTEGER DEFAULT 0,
    dataset_pc_pass_rate DOUBLE PRECISION,
    is_deprecated BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset_id, region, delay, universe)
);

CREATE TABLE IF NOT EXISTS data_fields (
    field_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    region TEXT NOT NULL,
    delay INTEGER NOT NULL,
    universe TEXT NOT NULL,
    field_type TEXT NOT NULL CHECK (field_type IN ('MATRIX', 'VECTOR', 'GROUP', 'UNIVERSE')),
    description TEXT,
    coverage DOUBLE PRECISION,
    alpha_count INTEGER DEFAULT 0,
    user_count INTEGER DEFAULT 0,
    is_deprecated BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (field_id, region, delay, universe)
);

CREATE INDEX IF NOT EXISTS idx_data_fields_lookup
    ON data_fields (region, delay, universe, field_type)
    WHERE NOT is_deprecated;

CREATE TABLE IF NOT EXISTS powerpool_themes (
    theme_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    delay INTEGER NOT NULL,
    universe TEXT NOT NULL,
    eligible_datasets JSONB NOT NULL DEFAULT '[]'::jsonb,
    required_neutralization TEXT,
    start_date DATE,
    end_date DATE,
    multiplier DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL CHECK (
        status IN ('DISCOVERED', 'VERIFIED_ACTIVE', 'EXPIRING_SOON', 'EXPIRED', 'SYNC_ERROR')
    ),
    monthly_pure_quota_used INTEGER NOT NULL DEFAULT 0,
    last_verified_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_powerpool_themes_status
    ON powerpool_themes (status, region, delay, universe);

CREATE TABLE IF NOT EXISTS blueprints (
    blueprint_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    track TEXT NOT NULL CHECK (track IN ('REGULAR', 'POWER_POOL')),
    template_family TEXT NOT NULL,
    template_expr TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    region TEXT NOT NULL,
    universe TEXT NOT NULL DEFAULT 'TOP3000',
    delay INTEGER NOT NULL DEFAULT 1,
    dataset_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    theme_id TEXT REFERENCES powerpool_themes(theme_id),
    trial_count_n INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS simulations (
    sim_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    brain_sim_id TEXT,
    progress_url TEXT,
    batch_id TEXT,
    brain_alpha_id TEXT,
    blueprint_id UUID REFERENCES blueprints(blueprint_id),
    parent_sim_id UUID REFERENCES simulations(sim_id),
    track TEXT NOT NULL CHECK (track IN ('REGULAR', 'POWER_POOL')),
    stage INTEGER NOT NULL CHECK (stage IN (1, 2, 3)),
    theme_id TEXT REFERENCES powerpool_themes(theme_id),
    raw_expr TEXT NOT NULL,
    canonical_abs_hash TEXT NOT NULL,
    sign_bit SMALLINT NOT NULL CHECK (sign_bit IN (-1, 1)),
    settings_hash TEXT NOT NULL,
    settings_json JSONB NOT NULL,
    op_count_post_wrap INTEGER NOT NULL,
    unique_field_count_post_wrap INTEGER NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    sharpe DOUBLE PRECISION,
    fitness DOUBLE PRECISION,
    turnover DOUBLE PRECISION,
    returns DOUBLE PRECISION,
    drawdown DOUBLE PRECISION,
    margin DOUBLE PRECISION,
    two_year_sharpe DOUBLE PRECISION,
    sub_universe_sharpe DOUBLE PRECISION,
    investability_sharpe DOUBLE PRECISION,
    is_checks_json JSONB,
    themes_json JSONB,
    status TEXT NOT NULL CHECK (
        status IN (
            'QUEUED',
            'IN_FLIGHT',
            'POLLING',
            'COMPLETED',
            'FAILED_SYNTAX',
            'REPAIRING',
            'AUTH_PAUSED',
            'DEAD_LETTER'
        )
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Partial unique index prevents duplicate active/completed sims while allowing repaired retries
CREATE UNIQUE INDEX IF NOT EXISTS uq_simulations_active_dedup
    ON simulations (canonical_abs_hash, sign_bit, settings_hash)
    WHERE status NOT IN ('FAILED_SYNTAX', 'DEAD_LETTER');

CREATE INDEX IF NOT EXISTS idx_simulations_status_stage
    ON simulations (status, track, stage, created_at);

CREATE TABLE IF NOT EXISTS submitted_alphas (
    brain_alpha_id TEXT PRIMARY KEY,
    region TEXT NOT NULL,
    track TEXT NOT NULL CHECK (track IN ('REGULAR', 'POWER_POOL')),
    theme_id TEXT REFERENCES powerpool_themes(theme_id),
    dual_class_flag TEXT,
    is_end_date DATE,
    in_sc_pool BOOLEAN NOT NULL DEFAULT TRUE,
    in_active_combo BOOLEAN NOT NULL DEFAULT FALSE,
    submitted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    os_sharpe DOUBLE PRECISION,
    os_decay_ratio DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS staging_vault (
    vault_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sim_id UUID NOT NULL UNIQUE REFERENCES simulations(sim_id),
    brain_alpha_id TEXT,
    track TEXT NOT NULL CHECK (track IN ('REGULAR', 'POWER_POOL')),
    theme_id TEXT REFERENCES powerpool_themes(theme_id),
    dual_class_flag TEXT NOT NULL CHECK (
        dual_class_flag IN ('PP_REGULAR', 'PP_ATOM', 'PURE_PP', 'REGULAR')
    ),
    max_local_sc DOUBLE PRECISION,
    pc_score DOUBLE PRECISION,
    ac_marginal_combo_ir DOUBLE PRECISION,
    rationale_text TEXT,
    vault_rank INTEGER,
    status TEXT NOT NULL DEFAULT 'CANDIDATE' CHECK (
        status IN ('CANDIDATE', 'THEME_HOLD', 'SUBMITTED', 'ARCHIVED')
    ),
    last_rescored_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS error_memory (
    operator TEXT NOT NULL,
    field_type TEXT NOT NULL,
    error_signature TEXT NOT NULL,
    rewrite_rule TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (operator, field_type, error_signature)
);

CREATE TABLE IF NOT EXISTS bandit_state (
    track TEXT NOT NULL CHECK (track IN ('REGULAR', 'POWER_POOL')),
    feature_schema_hash TEXT NOT NULL,
    feature_names JSONB NOT NULL,
    a_matrix JSONB NOT NULL,
    b_vector JSONB NOT NULL,
    gamma DOUBLE PRECISION NOT NULL DEFAULT 0.99,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (track, feature_schema_hash)
);

CREATE TABLE IF NOT EXISTS gateway_state (
    key TEXT PRIMARY KEY,
    value_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Phase 2 idempotent schema upgrades for funnel lineage, DSR, GA generation, and stability
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS funnel_processed BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS dsr_prob DOUBLE PRECISION;
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS ga_generation INTEGER NOT NULL DEFAULT 0;
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS yearly_stats_json JSONB;
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS is_sign_flip_child BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS decorrelation_parent_id UUID REFERENCES simulations(sim_id);

CREATE INDEX IF NOT EXISTS idx_simulations_funnel
    ON simulations (status, stage, funnel_processed, created_at);

-- Phase 3 idempotent schema upgrades for episode-level bandit tracking
ALTER TABLE blueprints ADD COLUMN IF NOT EXISTS bandit_updated_at TIMESTAMPTZ;
ALTER TABLE bandit_state ADD COLUMN IF NOT EXISTS episode_count INTEGER NOT NULL DEFAULT 0;

-- Self-learning Stage 3 Ollama critic episodes (tracks diagnosis, repairs & outcome reward)
CREATE TABLE IF NOT EXISTS critic_episodes (
    episode_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    parent_sim_id UUID NOT NULL REFERENCES simulations(sim_id),
    child_sim_id UUID NOT NULL UNIQUE REFERENCES simulations(sim_id),
    track TEXT NOT NULL CHECK (track IN ('REGULAR', 'POWER_POOL')),
    region TEXT NOT NULL,
    failure_signature TEXT NOT NULL,
    strategy_tag TEXT NOT NULL,
    diagnosis TEXT NOT NULL DEFAULT '',
    parent_expr TEXT NOT NULL,
    child_expr TEXT NOT NULL,
    parent_sharpe DOUBLE PRECISION,
    parent_fitness DOUBLE PRECISION,
    parent_turnover DOUBLE PRECISION,
    parent_failed_count INTEGER NOT NULL DEFAULT 0,
    child_sharpe DOUBLE PRECISION,
    child_fitness DOUBLE PRECISION,
    child_turnover DOUBLE PRECISION,
    child_failed_count INTEGER,
    child_status TEXT,
    reward DOUBLE PRECISION,
    resolved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_critic_episodes_unresolved
    ON critic_episodes (resolved, created_at);
CREATE INDEX IF NOT EXISTS idx_critic_episodes_lessons
    ON critic_episodes (failure_signature, track, resolved, reward DESC);

CREATE TABLE IF NOT EXISTS mined_papers (
    paper_key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT,
    published_date TEXT,
    abstract_excerpt TEXT,
    hypotheses_generated INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Allow THEME_HOLD status in existing staging_vault tables
ALTER TABLE staging_vault DROP CONSTRAINT IF EXISTS staging_vault_status_check;
ALTER TABLE staging_vault
    ADD CONSTRAINT staging_vault_status_check
    CHECK (status IN ('CANDIDATE', 'THEME_HOLD', 'SUBMITTED', 'ARCHIVED'));

-- Stage 3 near-miss rescue lineage & telemetry
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS rescue_depth INTEGER NOT NULL DEFAULT 0;
ALTER TABLE simulations ADD COLUMN IF NOT EXISTS rescue_reason TEXT;
CREATE INDEX IF NOT EXISTS idx_simulations_rescue
    ON simulations (rescue_reason, status)
    WHERE rescue_reason IS NOT NULL;
