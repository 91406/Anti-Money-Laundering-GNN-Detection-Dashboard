# Anti-Money Laundering System using Graph Neural Network (GNN)

Bank transactions ko ek **graph** maana gaya hai (account = node, transaction = edge).
Ek 2-layer **GCN** (Graph Convolutional Network) suspicious accounts detect karta hai.
GNN pure NumPy me implement hai (manual backprop + Adam), PyTorch ki zaroorat nahi.

## Folder structure
```
aml_gnn_project/
├── data/
│   ├── transactions.csv        # 1500 transactions (edges)
│   └── accounts.csv            # 350 accounts (nodes + label)
├── outputs/                    # run ke baad bante hain
│   ├── account_risk_scores.csv
│   ├── transaction_alerts.csv
│   ├── metrics.json
│   ├── training_curves.png
│   └── network_risk_graph.png
├── generate_dataset.py         # synthetic dataset generator
├── train_gnn.py                # GNN model + evaluation
├── run_all.sh
└── requirements.txt
```

## Run
```bash
pip install -r requirements.txt
python generate_dataset.py     # (optional – CSV already included)
python train_gnn.py
```

## Dataset columns
**transactions.csv**: txn_id, sender, receiver, amount, timestamp, txn_type, country, is_laundering
**accounts.csv**: account_id, account_age_days, kyc_level, country_risk, is_business, avg_balance, is_suspicious

Laundering patterns embedded: **Smurfing** (10k threshold ke neeche chhote transfers),
**Circular flow** (A→B→C→A), **Layering** (fan-out → fan-in via shell accounts, high-risk countries).
Decoys bhi hain (payroll, legit loan cycles, innocent near-threshold deposits) taaki problem realistic rahe.

## Model
- Node features: in/out degree, amounts, unique counterparties, near-threshold count, cross-border count, flow ratio + KYC/age/country risk
- GCN: `softmax( Â · ReLU(Â X W1) · W2 )`, Â = D^-1/2 (A+I) D^-1/2
- Class-weighted cross-entropy (imbalance handle), dropout, L2, Adam, best-val-AUC checkpoint
- Baseline: Logistic Regression (bina graph ke)

## Results (test set, 105 accounts)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **GCN** | 0.920 | 1.000 | 0.958 | 0.992 |
| Logistic Regression | 0.741 | 0.870 | 0.800 | 0.970 |

## Note
Data synthetic hai (demo/academic use). Real bank data par use karne ke liye CSV columns same
rakhkar files replace kar do. Upgrade ideas: PyTorch Geometric (GraphSAGE/GAT), temporal features,
edge-level classification, IBM AML dataset.
