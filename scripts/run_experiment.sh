#!/usr/bin/env bash
set -euo pipefail

python -m tw_quant_lab.cli_data --source sample
python -m tw_quant_lab.cli_experiment
python -m tw_quant_lab.cli_report
