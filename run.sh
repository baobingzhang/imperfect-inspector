#!/usr/bin/env bash
# Reproduce the analyses and figures from the released verdict/label records.
#   ./run.sh          quick mode (fewer replicates, ~5 min on a laptop)
#   FULL=1 ./run.sh   the paper's settings (bootstrap 1000, 2000 / 200 replicates; hours)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results figures
for f in data/*.jsonl.gz; do [ -f "${f%.gz}" ] || gunzip -k "$f"; done

if [ "${FULL:-0}" = 1 ]; then BOOT=1000; CREPS=2000; SREPS=200; else BOOT=100; CREPS=200; SREPS=20; fi
V2=data/instances_v2.jsonl
echo "[1/6] per-cell inspection statistics (fig_data.py)"
python3 scripts/fig_data.py > results/fig_data.log
echo "[2/6] blind-spot slopes per family"
python3 scripts/family_slopes.py --records $V2 --boot $BOOT --out results/family_slopes.json > /dev/null
echo "[3/6] regenerate-loop benefit, SQL and BIRD"
python3 scripts/regen_benefit.py --records data/instances_gen14_sqlbird.jsonl --K 3 --boot $BOOT --out results/sqlbird_regen_K3.json > /dev/null
echo "[4/6] what n oracle labels certify (fixed budgets)"
python3 scripts/cert_compare.py --records $V2 --ns 50 100 200 400 --reps $CREPS --out results/cert_compare.json > /dev/null
echo "[5/6] sequential retention audit (two-sided registered, one-sided post hoc)"
python3 scripts/sequential_audit.py --records $V2 --reps $SREPS --out results/seq_audit.json > /dev/null
python3 scripts/sequential_audit_onesided.py --records $V2 --reps $SREPS --out results/seq_audit_onesided.json > /dev/null
echo "[6/6] figures and headline numbers"
python3 scripts/make_figs.py
python3 scripts/check_numbers.py
