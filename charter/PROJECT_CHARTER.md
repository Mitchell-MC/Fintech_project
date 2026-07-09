# Consulting Project Charter — Real-Time Transaction Fraud & AML Monitoring Platform

## Client Problem Statement
A payments processor / neobank must approve or decline card transactions within
milliseconds while simultaneously proving to regulators that it is monitoring
for money laundering. Today's end-of-day batch review is too slow to stop a
fraudulent charge before it settles, and too coarse to catch structuring
patterns spread across many small transfers.

## Business KPIs
| KPI | Definition | Target |
|---|---|---|
| Detection Latency | Time from event ingestion to a risk decision being available | < 2 seconds p95 |
| False Positive Rate | Alerts that a compliance analyst dispositions as not-suspicious | Track over time; not gated in this portfolio build |
| Alert Precision / Recall | Model precision/recall against labeled fraud at the alert threshold | Precision ≥ 0.90, Recall ≥ 0.90 on the held-out time-based test split |
| SAR-Candidate Volume | Count of AML rule flags (structuring, watchlist match) per period | Reported, not targeted — volume depends on real transaction mix |
| Alert-to-Disposition Time | Time from an alert landing in the queue to analyst review | Out of scope for this build (would require a case-management system) |

## Scope
**In scope:**
- Real-time card transaction ingestion via Kafka
- Inline ML fraud scoring (velocity, geo-velocity, amount anomaly, device novelty)
- Deterministic AML rule engine: sanctions/watchlist screening, structuring detection
- Bronze/silver/gold Lakehouse layers (Delta Lake) with PII masking at the gold boundary
- Compliance analyst review dashboard with role-gated PII resolution

**Out of scope (explicitly deferred):**
- Real payment network integration (Stripe/Adyen/card network APIs) — synthetic data only
- Case management / analyst disposition workflow and SAR e-filing
- Fuzzy/phonetic name matching for watchlist screening (exact match only)
- Multi-currency / FX normalization (covered by the companion batch reconciliation project)
- Production secrets management (PII tokenization key is a placeholder constant, not pulled from a secrets manager)

## Transaction Lifecycle Mapped
```
card swipe / online checkout
   -> event published to transactions.raw (Kafka)
   -> streaming consumer: feature computation (Redis-backed account state)
   -> inline XGBoost fraud score + deterministic AML rule evaluation
   -> bronze (raw + ingestion metadata) / silver (cleaned, full PII) / gold (masked, risk-scored)
   -> alerts >= threshold republished to transactions.flagged
   -> compliance dashboard reads gold; PII resolution requires the compliance-role passphrase
```

## Definitions
- **Fraud alert**: `fraud_score >= 0.75` (config.FRAUD_SCORE_ALERT_THRESHOLD)
- **Structuring pattern**: ≥3 wire/ACH transfers between 90–99% of the $10,000 CTR
  reporting threshold within a rolling 24-hour window, summing at or above $10,000
- **Watchlist match**: exact, case/punctuation-normalized match of `customer_name`
  against the sanctions watchlist
- **PII-safe (gold)**: no raw `customer_name`; only a masked display value and an
  HMAC token usable to re-resolve identity under compliance-role access

## Data Sources
- Synthetic transaction generator (`fraud_aml.data_generation`), designed to mirror
  PaySim/IEEE-CIS-style fraud dataset conventions but purpose-built for this
  pipeline's feature set (geo-velocity, device novelty, wire structuring)
- Synthetic OFAC-SDN-style sanctions watchlist (150 entities) — swapping in the real
  OFAC SDN CSV for production use is a one-line change to `config.WATCHLIST_PATH`
  provided the column names are matched in `aml/rules.py`
