#!/usr/bin/env bash
set -euo pipefail
echo "=== Reproducing IEEE RST & NSB-FSA v2 Experiments (Seeds 42..71) ==="
python benchmarks/run_ieee_remediation_suite.py
python benchmarks/run_ieee_remediation_part2.py
python benchmarks/run_remaining_tasks_part1.py
python benchmarks/run_remaining_tasks_part2.py
python benchmarks/run_addenda_tasks.py
echo "=== All CSVs, JSONs, and Figures regenerated in results/ and paper_manuscript/figures/ ==="
