# Real-Time Transaction Fraud & AML Monitoring Platform

A streaming Lakehouse platform that scores payment transactions for fraud risk
within seconds of authorization and separately screens them against AML rules
(sanctions watchlist, structuring/smurfing detection) — with PII masked at the
analytics boundary and a compliance-role gate to re-resolve identity on a
flagged row. See [`charter/PROJECT_CHARTER.md`](charter/PROJECT_CHARTER.md) for
the business KPIs and scope this was built against.

This is the streaming/compliance counterpart to a companion batch payout
reconciliation project — together they cover both halves of fintech data
engineering: after-the-fact financial audit (batch) and real-time defense
(streaming).

## Architecture

```
 ┌──────────────┐     ┌───────────────────┐     ┌─────────────────────────────┐
 │  producer.py │────▶│ transactions.raw  │────▶│         consumer.py         │
 │ (live event  │     │      (Kafka)      │     │  1. compute_features()      │
 │  simulator)  │     └───────────────────┘     │     (Redis account state)   │
 └──────────────┘                               │  2. XGBoost inline scoring  │
                                                 │  3. AML rule engine         │
                                                 │  4. update_state()          │
                                                 └──────────────┬───────────────┘
                                                                │ micro-batch
                                    ┌───────────────────────────┼───────────────────────────┐
                                    ▼                           ▼                           ▼
                            bronze/transactions       silver/transactions          gold/fact_transaction_risk
                            (raw + ingest metadata)    (cleaned, full PII)         (risk-scored, PII-masked)
                                                                                              │
                                                                        ┌─────────────────────┴─────────────────────┐
                                                                        ▼                                           ▼
                                                          transactions.flagged (Kafka)              Streamlit compliance dashboard
                                                          (real-time alert stream)                  (PII-masked; role-gated resolve)
```

Bronze/silver/gold are real [Delta Lake](https://delta.io) tables written via
[`delta-rs`](https://github.com/delta-io/delta-rs) (the `deltalake` Python
package) — no JVM/Spark cluster required, which matters on a plain dev box
with no Java installed. Streaming state (per-account running mean/std,
velocity window, last known location, device set, wire/ACH structuring
window) lives in Redis, bounded and TTL'd — not the full event history.

## Key design decisions

- **Streaming, not batch, and here's why it's justified.** The companion
  reconciliation project argued *for* batch because accounting reconciles
  daily/weekly. Fraud decisions have to happen before a charge settles —
  the opposite constraint, and the reason this project exists as its
  complement.
- **Rules and ML are deliberately separate.** The fraud score comes from a
  model; AML flags (structuring, watchlist match) come from a fixed,
  versioned rule set (`aml/rules.py`, `RULESET_VERSION`). Regulators expect
  AML monitoring to be reconstructable from an explicit rule, not inferred
  from a model's weights.
- **One feature pipeline, two callers, to avoid train/serve skew.**
  `fraud_aml/features.py` defines `compute_features()`/`update_state()`
  against an `AccountStateStore` interface. Training
  (`InMemoryAccountStore`) and the live consumer (`RedisAccountStore`)
  call the *same* functions, so the model never sees a feature at serving
  time it didn't also see (identically computed) during training.
- **Time-based train/test split.** Fraud model evaluation uses a
  chronological split (train on the first 80% of days, test on the
  trailing 20%), not a random shuffle — a random split leaks an account's
  future behavior into training and overstates real-world performance.
- **PII is dropped at the gold boundary, not filtered at query time.**
  `lakehouse/tables.py` masks and HMAC-tokenizes `customer_name` when
  writing gold; the raw name never lands there. Resolving identity
  requires a token-join back to silver, gated behind a compliance
  passphrase in the dashboard — a stand-in for real row/column-level
  security (Unity Catalog, in production) that this environment doesn't
  have.
- **Write-Audit-Publish micro-batches, not blind appends.** Before a flush
  reaches the production Delta tables, `lakehouse/audit.py` runs a circuit-breaker
  audit — zero rows, duplicate `transaction_id` within the batch, staleness. A
  batch that fails is isolated to the dead-letter topic and trips
  `BatchAuditError` (the consumer stops rather than publish a green-but-wrong
  batch), so downstream keeps reading last-good data. Per-record schema
  validation can't catch this — duplicate rows are each individually valid, the
  *set* is broken (the Nov-2025 Cloudflare failure). Publishing is an idempotent
  Delta `MERGE` upsert on `transaction_id`, so a consumer restart/rebalance or a
  backfill re-run never double-counts.
- **Fail loud at the ingest boundary, quarantine bad data.** Raw events are
  validated against an explicit pydantic contract (`schema.py`) before scoring.
  A malformed or invalid event isn't swallowed by a catch-all `try/except` (which
  would let bad numbers flow silently into features and reports) and isn't
  dropped — it's published to `transactions.deadletter` with the rejection reason
  for later inspection/replay, and the stream keeps going. Genuine programming
  errors are left to crash. The streaming path logs structured JSON
  (`observability.py`), not `print`, so a failure is traceable to the exact event.
- **Self-contained synthetic data.** Kaggle credentials and live access to
  the OFAC SDN list weren't available in this environment, so both the
  historical training set and the sanctions watchlist are generated
  (`data_generation/`), deliberately shaped like their real-world
  counterparts (PaySim-style fraud patterns, OFAC-SDN-style watchlist
  columns) so swapping in the real sources later is a data-source change,
  not a pipeline rewrite.

## Results (synthetic historical set, time-based split)

| Metric | Value |
|---|---|
| Precision @ threshold (0.75) | 0.973 |
| Recall @ threshold (0.75) | 0.965 |
| ROC-AUC | 0.9997 |
| PR-AUC | 0.991 |

These numbers are high because the injected synthetic fraud patterns
(card-testing bursts, impossible travel, amount spikes, account takeover) are
cleanly separable by construction — that's a property of the synthetic
label, not a claim about real-world fraud detection performance. The point
of the exercise is the pipeline (feature parity between train/serve,
streaming state management, rule/model separation), not a state-of-the-art
model.

## Running it end-to-end

```bash
# 1. Start Kafka + Redis (docker-compose.yml already defines both)
docker compose up -d

# 2. Create Kafka topics (transactions.raw, transactions.flagged) -- via the
#    confluent-local MCP tool, or any Kafka admin client pointed at localhost:29092

# 3. Create an isolated venv and install dependencies
python -m venv .venv
./.venv/Scripts/pip install -r requirements.txt

# 4. Generate the synthetic watchlist + historical training data, then train the model
PYTHONPATH=src ./.venv/Scripts/python src/fraud_aml/data_generation/generate_watchlist.py
PYTHONPATH=src ./.venv/Scripts/python src/fraud_aml/data_generation/generate_historical_data.py
PYTHONPATH=src ./.venv/Scripts/python src/fraud_aml/ml/train_model.py

# 5. Run the live pipeline (in separate terminals)
PYTHONPATH=src ./.venv/Scripts/python src/fraud_aml/streaming/consumer.py
PYTHONPATH=src ./.venv/Scripts/python src/fraud_aml/streaming/producer.py --rate 8 --duration 120

# 6. View the compliance dashboard
./.venv/Scripts/python -m streamlit run src/fraud_aml/dashboard/app.py
```

Compliance-role passphrase for the dashboard's PII-resolution unlock defaults
to `audit-2026` (`config.COMPLIANCE_ROLE_PASSPHRASE`, override via env var).

## Dashboard design system & UI testing harness

The compliance dashboard's visual system (colors, typography, layout,
anti-patterns) is documented in [`DESIGN.md`](DESIGN.md) and enforced by
`tests/design/`, so it can't silently drift into a generic default-Streamlit
look as the dashboard grows. [`CLAUDE.md`](CLAUDE.md) has the pointer for
agent-driven UI work.

```bash
# Install dev deps (isolated in the same .venv) and Playwright's browser once
./.venv/Scripts/pip install -r requirements-dev.txt
./.venv/Scripts/python -m playwright install chromium

# Fast static checks: banned fonts/CSS anti-patterns, and every color
# traceable to an OKLCH token in design_tokens.py -- no browser needed
PYTHONPATH=src ./.venv/Scripts/python -m pytest tests/design/test_static_antipatterns.py

# Visual regression: launches the real dashboard, screenshots it, diffs
# against tests/design/visual/baseline/
PYTHONPATH=src ./.venv/Scripts/python tests/design/visual/run_visual_regression.py
```

If you change a color, edit the OKLCH triple in
`src/fraud_aml/dashboard/design_tokens.py` and rerun
`tools/generate_streamlit_config.py` to regenerate `.streamlit/config.toml` --
never hand-edit a hex value in either place.

## Pipeline & model testing

The AML rule engine, the feature pipeline, and the fraud model have the same
kind of enforced test coverage the dashboard's design system does:

```bash
# Unit tests for aml/rules.py and features.py (the Redis-backed train/serve
# parity test needs `docker compose up -d redis`; it skips with a clear
# message otherwise), plus a repeatable eval gate that retrains on the seeded
# synthetic dataset and asserts precision/recall against
# charter/PROJECT_CHARTER.md's targets (>= 0.90 / >= 0.90).
PYTHONPATH=src ./.venv/Scripts/python -m pytest tests/aml tests/features tests/eval tests/governance tests/streaming tests/lakehouse -v
```

`tests/lakehouse/` covers Write-Audit-Publish: the batch circuit breaker raises
on duplicate primary keys / zero rows / stale data before anything is published,
and the idempotent `MERGE` writers prove that replaying a batch (or an
overlapping one) doesn't duplicate rows in the Delta table.

`tests/streaming/` covers the fail-loud ingest boundary: the pydantic schema
contract rejects bad data (non-numeric/negative amount, out-of-range geo, missing
required field, non-ISO timestamp) rather than letting it flow downstream, and a
rejected event is routed to `transactions.deadletter` with its rejection reason
attached instead of being silently dropped or crashing the stream.

`tests/governance/` covers the table-driven layer: that the SCD2 field mapping
reproduces the exact gold PII-masking the dashboard depends on, that the AML
parameter table resolves the right effective row by transaction date, and that
both fail loud (raise) on an unknown transform or overlapping/absent rows rather
than silently passing bad data through.

`.github/workflows/tests.yml` runs this suite (plus the dashboard's static
anti-pattern checks) on every push/PR, with a Redis service container so the
parity test always runs in CI. Playwright's visual regression stays a manual
step -- see DESIGN.md for why a screenshot diff needs a human to look at it.

## Repository layout

| Path | Purpose |
|---|---|
| `charter/` | Consulting project charter — KPIs, scope, definitions |
| `governance/` | Table-driven SCD2 governance tables — field mappings, effective-dated AML parameters, lakehouse source registry (change a threshold/mapping with a dated row insert, not a code change) |
| `src/fraud_aml/config.py` | Shared paths, connection settings, AML-threshold bootstrap defaults |
| `src/fraud_aml/governance/` | Loaders + transform registry for the governance tables (SCD2-effective resolution) |
| `src/fraud_aml/data_generation/` | Synthetic historical dataset + watchlist generators |
| `src/fraud_aml/schema.py` | Pydantic ingest contract for raw events (fail-loud validation at the door) |
| `src/fraud_aml/observability.py` | Structured JSON logging setup (`get_logger`) |
| `src/fraud_aml/streaming/deadletter.py` | Dead-letter quarantine helpers for malformed/invalid events |
| `src/fraud_aml/features.py` | Shared feature engineering + `AccountStateStore` interface |
| `src/fraud_aml/ml/train_model.py` | Time-split XGBoost training with MLflow tracking |
| `src/fraud_aml/streaming/` | Kafka producer, consumer, Redis-backed state store |
| `src/fraud_aml/aml/rules.py` | Deterministic AML rule engine (watchlist + structuring) |
| `src/fraud_aml/lakehouse/tables.py` | Bronze/silver/gold Delta Lake writers (idempotent MERGE upsert), PII masking/tokenization |
| `src/fraud_aml/lakehouse/audit.py` | Batch data-quality circuit breaker (dup-PK / zero-row / freshness) for Write-Audit-Publish |
| `src/fraud_aml/dashboard/app.py` | Streamlit compliance review UI |
| `src/fraud_aml/dashboard/design_tokens.py` | OKLCH color/type/spacing tokens — the design system's source of truth |
| `DESIGN.md` / `CLAUDE.md` | Dashboard visual system + anti-patterns / lean project context for agent-driven work |
| `tests/design/` | Static design anti-pattern tests + Playwright visual-regression harness |
| `tests/aml/`, `tests/features/` | Unit tests for the rule engine and the shared feature pipeline (incl. Redis train/serve parity) |
| `tests/eval/` | Repeatable eval gate: retrains on seeded synthetic data, asserts precision/recall against the charter's KPIs |
| `.github/workflows/tests.yml` | CI: runs the above plus dashboard static checks on every push/PR |

## What's out of scope (see charter for the full list)

Real payment-network integration, a case-management/disposition workflow,
fuzzy/phonetic watchlist matching, multi-currency normalization (handled by
the companion batch project), and production-grade secrets management for
the PII tokenization key are all deliberately deferred — called out here so
scope reads as a decision, not an oversight.


