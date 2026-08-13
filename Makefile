# ---------------------------------------------------------------------------
# HATF LMS Early Warning POC
#
# Everything runs locally on CPU. `make demo` is the two-minute path.
# Windows users without `make`: use the equivalent `.\make.ps1 <target>`.
# ---------------------------------------------------------------------------

UV      ?= uv
PY      := $(UV) run python
CONFIG  ?= demo.yaml
API_PORT       ?= 8000
WEB_PORT       ?= 3000
DASHBOARD_PORT ?= 8501

export HATF_CONFIG := $(CONFIG)

.DEFAULT_GOAL := help
.PHONY: help install data features train predict artifacts pipeline evidence demo api web \
        web-install web-build dashboard test typecheck lint ablation baselines full clean clean-all

help:  ## Show the available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

# --- Python pipeline -------------------------------------------------------

install:  ## Create the virtual environment and install dependencies (uv)
	$(UV) sync

data:  ## Generate the synthetic LMS dataset
	$(PY) -m src.data.generate_synthetic --config $(CONFIG)

features:  ## Build leakage-free temporal features
	$(PY) -m src.features.build_features --config $(CONFIG)

train:  ## Train HATF and write metrics + fairness artifacts
	$(PY) -m src.models.train --config $(CONFIG)

predict:  ## Precompute cohort predictions so the dashboard opens instantly
	$(PY) -m src.models.predict --config $(CONFIG)

artifacts:  ## Write the sample explanation and attention plot
	$(PY) -m scripts.generate_sample_outputs --config $(CONFIG)

pipeline: data features train predict artifacts  ## Run the whole pipeline end to end

evidence: pipeline baselines ablation  ## Pipeline plus both measured comparisons

# --- Serving ---------------------------------------------------------------

api:  ## Start the REST API (http://localhost:8000/docs)
	$(UV) run uvicorn src.api.main:app --reload --port $(API_PORT)

web-install:  ## Install the Next.js dashboard dependencies
	cd frontend && npm install

web: web-install  ## Start the Next.js dashboard (http://localhost:3000) - needs `make api`
	cd frontend && npm run dev

web-build: web-install  ## Production build of the Next.js dashboard
	cd frontend && npm run build

dashboard:  ## Start the lightweight Streamlit dashboard instead (http://localhost:8501)
	$(UV) run streamlit run src/dashboard/app.py --server.port $(DASHBOARD_PORT)

demo: install pipeline web-install  ## Full demo: build everything, then start the API and dashboard
	@echo ""
	@echo "  Pipeline ready."
	@echo "  API       -> http://localhost:$(API_PORT)/docs"
	@echo "  Dashboard -> http://localhost:$(WEB_PORT)"
	@echo "  Ctrl-C stops both."
	@echo ""
	@$(UV) run uvicorn src.api.main:app --port $(API_PORT) --host 127.0.0.1 & \
	 sleep 5 ; \
	 cd frontend && npm run dev

# --- Quality ---------------------------------------------------------------

test:  ## Run the Python test suite
	$(UV) run pytest -q

typecheck:  ## Type-check the Next.js dashboard
	cd frontend && npm run typecheck

lint:  ## Check lint rules (optional, needs ruff)
	$(UV) run --with ruff ruff check src tests scripts

ablation:  ## Measure the effect of the fairness regulariser (trains twice)
	$(PY) -m scripts.run_fairness_ablation --config $(CONFIG)

baselines:  ## Reproduce the paper's Table 2 comparison (trains 8 models)
	$(PY) -m scripts.run_baseline_comparison --config $(CONFIG)

full:  ## Run the full 1200-student / 12-week profile instead of the demo profile
	$(MAKE) pipeline CONFIG=base.yaml

# --- Housekeeping ----------------------------------------------------------

clean:  ## Remove generated data and prediction caches
	rm -rf data/raw/* data/processed/* artifacts/predictions/*
	@touch data/raw/.gitkeep data/processed/.gitkeep artifacts/predictions/.gitkeep

clean-all: clean  ## Also remove the trained model and every report
	rm -rf artifacts/model/* artifacts/metrics/* artifacts/fairness/* artifacts/explanations/* artifacts/plots/*
