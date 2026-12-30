"""
Anti-Money Laundering using a Graph Neural Network (2-layer GCN, pure NumPy).
Task: node classification -> is an account suspicious?
Also scores every transaction by the risk of its endpoints.
"""
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

rng = np.random.default_rng(0)
acc = pd.read_csv("data/accounts.csv"); tx = pd.read_csv("data/transactions.csv")
idx = {a: i for i, a in enumerate(acc.account_id)}; N = len(acc)
tx["s"] = tx.sender.map(idx); tx["r"] = tx.receiver.map(idx)

# ---------- 1. Node features ----------
F = pd.DataFrame(index=range(N))
for name, col in [("out", "s"), ("in", "r")]:
    g = tx.groupby(col)["amount"]
    F[f"{name}_deg"] = g.count(); F[f"{name}_sum"] = g.sum(); F[f"{name}_mean"] = g.mean()
F["uniq_out"] = tx.groupby("s")["r"].nunique(); F["uniq_in"] = tx.groupby("r")["s"].nunique()
near = tx[(tx.amount >= 8500) & (tx.amount < 10000)]
F["near_thr_out"] = near.groupby("s").size()
F["xborder"] = tx[tx.country != "IN"].groupby("s").size()
F = F.fillna(0)
F["flow_ratio"] = (F.out_sum + 1) / (F.in_sum + 1)
for c in ["out_sum", "in_sum", "out_mean", "in_mean"]: F[c] = np.log1p(F[c])
F["flow_ratio"] = np.log(F.flow_ratio)
for c in ["account_age_days", "kyc_level", "country_risk", "is_business"]: F[c] = acc[c].values
F["log_balance"] = np.log1p(acc.avg_balance.values)
X = StandardScaler().fit_transform(F.values); y = acc.is_suspicious.values

# ---------- 2. Graph: symmetric-normalised adjacency with self loops ----------
A = np.zeros((N, N))
for s, r in zip(tx.s, tx.r): A[s, r] = A[r, s] = 1
A += np.eye(N); d = A.sum(1); A = A / np.sqrt(np.outer(d, d))

# ---------- 3. Split ----------
tr, te = train_test_split(np.arange(N), test_size=0.3, stratify=y, random_state=1)
tr, va = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=1)

# ---------- 4. GCN with manual back-prop ----------
H, C, LR, WD, EPOCHS, DROP = 32, 2, 0.01, 5e-4, 300, 0.3
def glorot(a, b): l = np.sqrt(6 / (a + b)); return rng.uniform(-l, l, (a, b))
P = dict(W1=glorot(X.shape[1], H), b1=np.zeros(H), W2=glorot(H, C), b2=np.zeros(C))
M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
AX = A @ X
cw = len(tr) / (2 * np.bincount(y[tr])); Y = np.eye(C)[y]

def forward(train=False):
    Z1 = AX @ P["W1"] + P["b1"]; H1 = np.maximum(Z1, 0)
    mask = (rng.random(H1.shape) > DROP) / (1 - DROP) if train else 1.0
    H1d = H1 * mask; AH = A @ H1d
    Z2 = AH @ P["W2"] + P["b2"]
    E = np.exp(Z2 - Z2.max(1, keepdims=True)); Pr = E / E.sum(1, keepdims=True)
    return Z1, mask, AH, Pr

best, best_P, hist = -1, None, []
for ep in range(1, EPOCHS + 1):
    Z1, mask, AH, Pr = forward(train=True)
    w = np.zeros(N); w[tr] = cw[y[tr]]
    loss = -(w[tr] * np.log(Pr[tr, y[tr]] + 1e-9)).sum() / w[tr].sum()
    dZ2 = (Pr - Y) * w[:, None] / w[tr].sum()
    G = dict(W2=AH.T @ dZ2 + WD * P["W2"], b2=dZ2.sum(0))
    dZ1 = (A.T @ (dZ2 @ P["W2"].T)) * mask * (Z1 > 0)
    G["W1"] = AX.T @ dZ1 + WD * P["W1"]; G["b1"] = dZ1.sum(0)
    for k in P:                                    # Adam
        M[k] = .9 * M[k] + .1 * G[k]; V[k] = .999 * V[k] + .001 * G[k] ** 2
        P[k] -= LR * (M[k] / (1 - .9 ** ep)) / (np.sqrt(V[k] / (1 - .999 ** ep)) + 1e-8)
    pv = forward()[3][:, 1]; auc = roc_auc_score(y[va], pv[va])
    hist.append((loss, auc))
    if auc >= best: best, best_P = auc, {k: v.copy() for k, v in P.items()}
    if ep % 50 == 0: print(f"epoch {ep:3d} | loss {loss:.4f} | val AUC {auc:.4f}")
P = best_P; prob = forward()[3][:, 1]

# ---------- 5. Evaluation (GCN vs. plain Logistic Regression baseline) ----------
def report(name, p):
    pred = (p[te] >= 0.5).astype(int)
    r = dict(model=name, precision=precision_score(y[te], pred), recall=recall_score(y[te], pred),
             f1=f1_score(y[te], pred), roc_auc=roc_auc_score(y[te], p[te]),
             confusion_matrix=confusion_matrix(y[te], pred).tolist())
    print(f"\n{name}\n  P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} AUC={r['roc_auc']:.3f}\n  CM={r['confusion_matrix']}")
    return r
lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[tr], y[tr])
results = [report("GCN (graph)", prob), report("Logistic Regression (no graph)", lr.predict_proba(X)[:, 1])]
json.dump(results, open("outputs/metrics.json", "w"), indent=2)

# ---------- 6. Outputs ----------
acc["risk_score"] = prob.round(4); acc["predicted_suspicious"] = (prob >= .5).astype(int)
acc.sort_values("risk_score", ascending=False).to_csv("outputs/account_risk_scores.csv", index=False)
tx["risk_score"] = ((prob[tx.s] + prob[tx.r]) / 2).round(4)
tx["alert"] = (tx.risk_score >= .5).astype(int)
tx.drop(columns=["s", "r"]).sort_values("risk_score", ascending=False).to_csv("outputs/transaction_alerts.csv", index=False)
print(f"\nTransactions flagged: {tx.alert.sum()} / {len(tx)}  (true laundering txns caught: {int(((tx.alert==1)&(tx.is_laundering==1)).sum())}/{int(tx.is_laundering.sum())})")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([h[0] for h in hist]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot([h[1] for h in hist], c="g"); ax[1].set_title("Validation ROC-AUC"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig("outputs/training_curves.png", dpi=130); plt.close()

G = nx.DiGraph(); G.add_nodes_from(range(N)); G.add_edges_from(zip(tx.s, tx.r))
pos = nx.spring_layout(G, seed=3, k=.25)
plt.figure(figsize=(11, 8))
nx.draw_networkx_edges(G, pos, alpha=.15, arrows=False)
nx.draw_networkx_nodes(G, pos, node_size=22 + 160 * prob, node_color=prob, cmap="coolwarm", vmin=0, vmax=1)
plt.title("Transaction network – node colour/size = GNN risk score (red = suspicious)"); plt.axis("off")
plt.tight_layout(); plt.savefig("outputs/network_risk_graph.png", dpi=130); plt.close()
print("Saved results to outputs/")
