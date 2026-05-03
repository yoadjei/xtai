#!/usr/bin/env bash
# End-to-end reproduction of XTAI 2026 paper results.
# Run from the repo root: bash scripts/run_all.sh

set -euo pipefail

echo "=== XTAI 2026 — Full Reproduction Pipeline ==="

# 0. install dependencies
pip install -q -r requirements.txt

RESULTS_DIR="results"
CKPT_DIR="$RESULTS_DIR/checkpoints"
FIGURES_DIR="figures"

mkdir -p "$RESULTS_DIR" "$CKPT_DIR" "$FIGURES_DIR"

# 1. train all models (9 subjects × 2 archs × 5 seeds)
echo ""
echo "Step 1/3: Training models..."
python scripts/train.py --out_dir "$CKPT_DIR"

# 2. run transparency audit
echo ""
echo "Step 2/3: Running transparency audit..."
python scripts/evaluate.py --ckpt_dir "$CKPT_DIR" --out_dir "$RESULTS_DIR"

# 3. generate all figures
echo ""
echo "Step 3/3: Generating figures..."
python scripts/generate_xtai_figures.py

echo ""
echo "Done. Outputs:"
echo "  Audit results : $RESULTS_DIR/audit_results.json"
echo "  Figures       : $FIGURES_DIR/"
