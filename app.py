import streamlit as st
import pandas as pd
import json

st.set_page_config(page_title="AML GNN Dashboard", layout="wide")
st.title("🛡️ Anti-Money Laundering (GNN) Detection Dashboard")

# 1. Metrics dikhane ke liye
with open("outputs/metrics.json") as f:
    metrics = json.load(f)

st.subheader("📊 Model Performance Comparison")
st.json(metrics)

# 2. Graphs dikhane ke liye
col1, col2 = st.columns(2)
with col1:
    st.subheader("🕸️ Network Risk Graph")
    st.image("outputs/network_risk_graph.png")
with col2:
    st.subheader("📈 Training Curves")
    st.image("outputs/training_curves.png")

# 3. Tables dikhane ke liye
st.subheader("🚨 Flagged Suspicious Transactions")
alerts = pd.read_csv("outputs/transaction_alerts.csv")
st.dataframe(alerts)

st.subheader("👤 Account Risk Scores")
scores = pd.read_csv("outputs/account_risk_scores.csv")
st.dataframe(scores)