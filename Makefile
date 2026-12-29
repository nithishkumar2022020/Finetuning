PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: install curate sync-data verify-placeholder verify-real lint test ui-install ui-test ui-build deploy deploy-pages zero-cost-check verify-zero-cost clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

curate:
	$(PYTHON) -m toolforge.data.curate --output-dir data/processed

sync-data:
	$(PYTHON) scripts/sync_dashboard_data.py

verify-placeholder:
	$(PYTHON) scripts/verify_artifacts.py --allow-placeholder

verify-real:
	$(PYTHON) scripts/verify_artifacts.py --require-real-gpu

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src/toolforge

test:
	$(PYTHON) -m pytest
	$(PYTHON) scripts/verify_artifacts.py --allow-placeholder

ui-install:
	npm --prefix dashboard ci

ui-test:
	npm --prefix dashboard run test -- --run

ui-build: sync-data
	npm --prefix dashboard run build

deploy: ui-build zero-cost-check
	npx --prefix dashboard wrangler pages deploy dashboard/dist --project-name=toolforge-workbench --branch=main --commit-dirty=true

deploy-pages: deploy

zero-cost-check:
	bash infra/verify_zero_cost.sh

verify-zero-cost: zero-cost-check

clean:
	bash infra/cleanup_local.sh
