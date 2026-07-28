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
- **Bronze is genuinely replayable, and the layers are derived, not parallel.**
  `rebuild.py` reconstructs silver from bronze and gold from silver, so the
  medallion layers are actually chained rather than three writes of the same
  in-memory dict. The two halves cost very different things: `bronze → silver`
  must replay per-account state in event order (features depend on state as of
  each event, so there's no way to rebuild a date slice without warm state from
  before it), while `silver → gold` is a pure function — no Redis, no history
  replay. That asymmetry is the reason silver stores features at all.
- **Data quality is asserted against the tables, not just the writers.**
  `lakehouse/expectations.py` declares per-table expectations (`Unique`,
  `Range`, `AcceptedValues`, `NotNull`, `MustNotExist`) plus a referential check
  that every `aml_flags.transaction_id` exists in gold. `MustNotExist` on
  gold's `customer_name` is the one that earns its keep: the writer unit tests
  prove `write_gold_batch()` strips PII, but only an on-disk check can prove
  that what's *actually in the table* came from that function.
- **Silver stores the feature vector, not just the cleaned event.** The
  features the model scores on (`features.FEATURE_COLUMNS`) depend on
  per-account state *as of the instant the event arrived*, and Redis holds
  that state only transiently — the velocity and wire windows are trimmed and
  TTL'd on every write. Persisting the exact features into silver is what
  makes gold reproducible from silver alone: re-scoring becomes a replay of
  one table, not a replay of the entire event history through a warm state
  store. Gold rounds those values for display; silver keeps full precision.
- **Replaying the stream is safe: bronze appends, silver/gold upsert.** A
  crash-restart or a deliberate backfill re-reads Kafka offsets the consumer
  has already seen. Silver and gold are merged on `transaction_id` so they
  hold exactly one row per transaction regardless, and a re-score under a new
  `model_version` overwrites rather than accumulates — without that, gold's
  one-row-per-scored-transaction grain (and every count and alert rate derived
  from it) was only correct if the pipeline never re-ran. Bronze stays
  append-only on purpose: it's the log of what arrived when. The AML audit
  table merges insert-only, so a replay can never rewrite an existing flag's
  `reason` or `_recorded_ts`.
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
# Runs everything: the aml/rules.py and features.py unit tests (the Redis-backed
# train/serve parity test needs `docker compose up -d redis`; it skips with a
# clear message otherwise), the lakehouse writer tests (PII masking, the
# insert-only audit trail, replay idempotency), the dashboard's static
# anti-pattern checks, and a repeatable eval gate that retrains on the seeded
# synthetic dataset and asserts precision/recall against
# charter/PROJECT_CHARTER.md's targets (>= 0.90 / >= 0.90).
./.venv/Scripts/python -m pytest -v
```

Test selection and `PYTHONPATH` both live in `pytest.ini`, so a bare `pytest`
collects the same suite locally and in CI. Hand-listing directories in the
workflow is what previously left `src/fraud_aml/lakehouse/tests/` out of CI --
including the test asserting a raw `customer_name` never reaches gold.

`.github/workflows/tests.yml` runs this suite on every push/PR with a Redis
service container so the parity test always runs in CI. Playwright's visual
regression stays a manual step -- see DESIGN.md for why a screenshot diff needs
a human to look at it.

## Repository layout

| Path | Purpose |
|---|---|
| `charter/` | Consulting project charter — KPIs, scope, definitions |
| `src/fraud_aml/config.py` | Shared thresholds, paths, connection settings |
| `src/fraud_aml/data_generation/` | Synthetic historical dataset + watchlist generators |
| `src/fraud_aml/features.py` | Shared feature engineering + `AccountStateStore` interface |
| `src/fraud_aml/ml/train_model.py` | Time-split XGBoost training with MLflow tracking |
| `src/fraud_aml/streaming/` | Kafka producer, consumer, Redis-backed state store |
| `src/fraud_aml/aml/rules.py` | Deterministic AML rule engine (watchlist + structuring) |
| `src/fraud_aml/lakehouse/tables.py` | Bronze/silver/gold Delta Lake writers, PII masking/tokenization, replay-idempotent upserts |
| `src/fraud_aml/rebuild.py` | Rebuilds silver from bronze and gold from silver — the backfill / re-score path |
| `src/fraud_aml/scoring.py` | Shared gold-record construction, used by both the live consumer and the rebuild |
| `src/fraud_aml/lakehouse/expectations.py` | Declarative per-table data-quality expectations + referential check |
| `tools/validate_lakehouse.py` | CLI that validates the lakehouse on disk; exits non-zero on any violation |
| `src/fraud_aml/lakehouse/tests/` | Unit tests for the Delta writers, the insert-only AML audit trail, replay idempotency, and the expectations |
| `src/fraud_aml/streaming/tests/` | Unit tests for the consumer's bronze/silver/gold record split and the Redis state store (Welford stats, window trimming) |
| `pytest.ini` | Single source of truth for test selection + `PYTHONPATH`, shared by local runs and CI |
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

## Interview / client pitch talking points

- **Streaming vs. batch, justified both ways** — I can articulate why
  streaming is correct here (sub-second fraud decisions) and why batch was
  correct on the companion reconciliation project (daily/weekly ledger
  close), rather than defaulting to one pattern everywhere.
- **Compliance as an architectural constraint, not a bolt-on** — PII
  masking happens at the write boundary into gold, and AML rules are kept
  explicitly separate from the ML score so every flag is reconstructable
  from a named, versioned rule.
- **Train/serve parity by construction** — the same feature functions run
  in training and in the live consumer against a common state-store
  interface, closing off a whole class of silent production underperformance.
- **Honest about synthetic-data ceilings** — the model's near-perfect
  metrics reflect cleanly separable injected patterns, not a claim of
  production-grade fraud detection; I can speak to what would degrade
  (label noise, adversarial pattern drift, class imbalance at real-world
  ratios) moving from this synthetic set to production traffic.
