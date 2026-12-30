#!/bin/bash
python3 generate_dataset.py   # creates data/accounts.csv + data/transactions.csv
python3 train_gnn.py          # trains GCN, writes outputs/
