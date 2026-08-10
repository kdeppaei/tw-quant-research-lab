.PHONY: install lint test data experiment report dashboard real-data walk-forward dashboard-real hypothesis smoke clean-generated

install:
	python -m pip install -e ".[dev]"

lint:
	python -m ruff check .

test:
	python -m pytest

data:
	python -m tw_quant_lab.cli_data --source sample

experiment:
	python -m tw_quant_lab.cli_experiment

report:
	python -m tw_quant_lab.cli_report

dashboard: experiment
	python -m tw_quant_lab.cli_dashboard

real-data:
	python -m tw_quant_lab.cli_data --config configs/real_data.yaml --source yahoo

walk-forward:
	python -m tw_quant_lab.cli_walk_forward --config configs/real_data.yaml

dashboard-real:
	python -m tw_quant_lab.cli_dashboard --input reports/real_data_generated --output reports/dashboard/real.html

hypothesis:
	python -m tw_quant_lab.cli_hypothesis

smoke: data experiment
	python -m tw_quant_lab.cli_dashboard

clean-generated:
	@echo "Generated files are intentionally not deleted automatically."
