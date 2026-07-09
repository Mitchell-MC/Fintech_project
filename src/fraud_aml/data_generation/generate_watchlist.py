"""
Generates a synthetic sanctions/watchlist file shaped like a real OFAC SDN extract
(entity name + list source + program). Kept self-contained so the pipeline runs
without external network access; swapping in the real OFAC SDN CSV
(https://sanctionslist.ofac.treas.gov/Home/SdnList) for production use only
requires pointing config.WATCHLIST_PATH at that file with matching column names.
"""
import csv
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from faker import Faker
from fraud_aml import config

SEED = 42
N_WATCHLIST_ENTRIES = 150
PROGRAMS = ["SDN-CYBER2", "SDN-NARCO", "SDN-TERRORISM", "SDN-FRAUD-RING", "NON-SDN-CONSOLIDATED"]


def generate_watchlist(seed: int = SEED, n_entries: int = N_WATCHLIST_ENTRIES) -> Path:
    random.seed(seed)
    fake = Faker()
    Faker.seed(seed)

    rows = []
    for i in range(n_entries):
        rows.append({
            "entity_id": f"SDN-{10000 + i}",
            "entity_name": fake.name().upper(),
            "program": random.choice(PROGRAMS),
            "list_source": "SIMULATED_OFAC_SDN",
        })

    config.WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.WATCHLIST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["entity_id", "entity_name", "program", "list_source"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} watchlist entries to {config.WATCHLIST_PATH}")
    return config.WATCHLIST_PATH


if __name__ == "__main__":
    generate_watchlist()
