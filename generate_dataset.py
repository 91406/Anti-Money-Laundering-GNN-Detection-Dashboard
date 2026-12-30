"""
Synthetic AML dataset generator.
Creates data/accounts.csv (nodes) and data/transactions.csv (edges, ~1500 rows)
with embedded laundering patterns: smurfing, circular flow, layering (fan-out/fan-in).
"""
import numpy as np, pandas as pd
from datetime import datetime, timedelta

rng = np.random.default_rng(42)
N_ACCOUNTS, N_TXNS = 350, 1500
START = datetime(2026, 1, 1)
COUNTRIES = ["IN", "US", "UK", "AE", "SG", "DE", "CY", "PA", "KY", "VG"]
HIGH_RISK = {"CY", "PA", "KY", "VG"}
TYPES = ["NEFT", "RTGS", "UPI", "IMPS", "WIRE"]

accounts = [f"ACC{1000+i}" for i in range(N_ACCOUNTS)]
perm = list(rng.permutation(accounts))
susp = set()
txns = []

def ts(day_lo=0, day_hi=330):
    d = rng.integers(day_lo, day_hi)
    return START + timedelta(days=int(d), hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))

def add(s, r, amt, t, typ, laundering, country=None):
    txns.append(dict(sender=s, receiver=r, amount=round(float(amt), 2), timestamp=t,
                     txn_type=typ, country=country or rng.choice(COUNTRIES),
                     is_laundering=int(laundering)))

def take(k):
    out = [perm.pop() for _ in range(k)]
    susp.update(out)
    return out

# ---- Pattern 1: Smurfing (structuring below 10,000 threshold) ----
for _ in range(4):
    mules = take(7); collector, dest = take(2)
    base = int(rng.integers(0, 280))
    for m in mules:
        for _ in range(int(rng.integers(2, 4))):
            add(m, collector, rng.uniform(8500, 9900), ts(base, base + 10), rng.choice(["UPI", "IMPS", "NEFT"]), 1)
    add(collector, dest, rng.uniform(80000, 120000), ts(base + 10, base + 15), "WIRE", 1, rng.choice(list(HIGH_RISK)))

# ---- Pattern 2: Circular flow (round-tripping) ----
for _ in range(4):
    k = int(rng.integers(4, 6)); ring = take(k)
    amt = rng.uniform(40000, 150000); base = int(rng.integers(0, 300))
    for rep in range(2):
        for i in range(k):
            amt *= rng.uniform(0.97, 0.995)
            add(ring[i], ring[(i + 1) % k], amt, ts(base + rep * 3, base + rep * 3 + 3), "RTGS", 1)

# ---- Pattern 3: Layering (fan-out then fan-in) ----
for _ in range(3):
    src = take(1)[0]; mids = take(5); dst = take(1)[0]
    total = rng.uniform(150000, 400000); base = int(rng.integers(0, 300))
    for m in mids:
        part = total / 5 * rng.uniform(0.9, 1.1)
        add(src, m, part, ts(base, base + 2), "WIRE", 1, rng.choice(COUNTRIES))
        add(m, dst, part * 0.98, ts(base + 2, base + 5), "WIRE", 1, rng.choice(list(HIGH_RISK)))

# ---- Decoys: legit patterns that look like laundering ----
dec = [perm.pop() for _ in range(40)]
for _ in range(3):                                   # legit payroll fan-out (employer -> many employees)
    emp = dec.pop(); base = int(rng.integers(0, 300))
    for w in rng.choice(accounts, 9, replace=False):
        if w != emp: add(emp, w, rng.uniform(25000, 70000), ts(base, base + 2), "NEFT", 0, "IN")
for _ in range(2):                                   # legit loan/rent cycle
    ring = [dec.pop() for _ in range(3)]; a = rng.uniform(5000, 30000)
    for i in range(3): add(ring[i], ring[(i + 1) % 3], a, ts(), "NEFT", 0, "IN")
for _ in range(25):                                  # innocent near-threshold deposits
    add(dec[-1 - int(rng.integers(0, 8))], rng.choice(accounts), rng.uniform(8800, 9950), ts(), rng.choice(TYPES), 0)
perm.extend(dec)
# ---- Normal traffic (fills up to N_TXNS), incl. some noise ----
normal_accs = [a for a in accounts if a not in susp]
merchants = list(rng.choice(normal_accs, 20, replace=False))
n_launder = len(txns)
while len(txns) < N_TXNS:
    s = rng.choice(list(susp)) if rng.random() < 0.10 else rng.choice(normal_accs)
    r = rng.choice(merchants) if rng.random() < 0.35 else rng.choice(accounts if rng.random() < 0.05 else normal_accs)
    if s == r: continue
    amt = float(np.clip(rng.lognormal(7.5, 1.0), 100, 60000))
    if rng.random() < 0.03: amt = rng.uniform(9000, 9900)       # innocent near-threshold noise
    add(s, r, amt, ts(), rng.choice(TYPES), 0, "IN" if rng.random() < .85 else None)

tx = pd.DataFrame(txns).sample(frac=1, random_state=1).sort_values("timestamp").reset_index(drop=True)
tx.insert(0, "txn_id", [f"TXN{100000+i}" for i in range(len(tx))])
tx["timestamp"] = tx["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

acc = pd.DataFrame({"account_id": accounts})
is_s = acc.account_id.isin(susp)
acc["account_age_days"] = np.where(is_s, rng.integers(30, 3000, N_ACCOUNTS), rng.integers(60, 4000, N_ACCOUNTS))
acc["kyc_level"] = np.where(is_s, rng.choice([1, 2, 3], N_ACCOUNTS, p=[.3, .4, .3]), rng.choice([1, 2, 3], N_ACCOUNTS, p=[.2, .4, .4]))
acc["country_risk"] = np.where(is_s, rng.choice([0, 1, 2], N_ACCOUNTS, p=[.45, .3, .25]), rng.choice([0, 1, 2], N_ACCOUNTS, p=[.65, .25, .1]))
acc["is_business"] = rng.integers(0, 2, N_ACCOUNTS)
acc["avg_balance"] = np.round(rng.lognormal(10, 1, N_ACCOUNTS), 2)
acc["is_suspicious"] = is_s.astype(int)

acc.to_csv("data/accounts.csv", index=False); tx.to_csv("data/transactions.csv", index=False)
print(f"accounts: {len(acc)} (suspicious {int(is_s.sum())}) | transactions: {len(tx)} (laundering {int(tx.is_laundering.sum())})")
