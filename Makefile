PYTHON ?= $(if $(wildcard .venvs/paperagent/bin/python),.venvs/paperagent/bin/python,python3)
CACHE_DIR ?= .cache/models
OUTPUT_DIR ?= eval/results/baseline-$(shell date -u +%Y%m%dT%H%M%SZ)
export HF_HUB_OFFLINE = 1
export TRANSFORMERS_OFFLINE = 1
export HF_HUB_DISABLE_PROGRESS_BARS = 1
export TOKENIZERS_PARALLELISM = false
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: check baseline verify-baseline check-scope check-agents check-memory check-browser check-performance check-vectors
.PHONY: check-compression check-migration replay-agent check-holdout

check:
	$(PYTHON) -B -m ruff check --no-cache .
	$(PYTHON) -B -m ruff check --no-cache --select F eval tests domain retrieval/provenance.py pipeline \
		web
	$(PYTHON) -B -m mypy --cache-dir=/dev/null
	$(PYTHON) -B -m pytest -p no:cacheprovider -q -rsx

baseline: OUTPUT_DIR := $(OUTPUT_DIR)
baseline:
	@test ! -e "$(OUTPUT_DIR)" || { echo "Choose a new OUTPUT_DIR to preserve existing results"; exit 1; }
	$(PYTHON) -B -m eval.validate_datasets
	$(PYTHON) -B -m eval.long_memory_data --validate-only
	$(PYTHON) -B -m eval.run_evaluation --suite retrieval --device cpu --cache-dir "$(CACHE_DIR)" --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) -B -m eval.verify_baseline "$(OUTPUT_DIR)"
	$(PYTHON) -B -m eval.verify_evidence --suite R --corpus-dir corpus --predictions "$(OUTPUT_DIR)"

check-holdout:
	@test -n "$(HOLDOUT_DIR)" || { echo "Set HOLDOUT_DIR to the separate holdout index"; exit 1; }
	$(PYTHON) -B -m eval.holdout score --corpus-dir "$(HOLDOUT_DIR)" --cache-dir "$(CACHE_DIR)" --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) -B -m eval.verify_evidence --suite holdout --corpus-dir "$(HOLDOUT_DIR)" --predictions "$(OUTPUT_DIR)"

verify-baseline:
	$(PYTHON) -B -m eval.verify_baseline "$(OUTPUT_DIR)"

check-scope:
	$(PYTHON) -B -m eval.verify_scope --cache-dir "$(CACHE_DIR)"

check-agents:
	$(PYTHON) -B -m eval.compare_agents --output-dir "$(OUTPUT_DIR)"

check-memory:
	$(PYTHON) -B -m eval.session_growth

check-compression:
	$(PYTHON) -B -m eval.compression_regression

check-migration:
	@test -n "$(SOURCE_ROOT)" || { echo "Set SOURCE_ROOT to a trusted 2d1b5dd checkout"; exit 1; }
	$(PYTHON) -B -m eval.migration_regression --source-root "$(SOURCE_ROOT)"

replay-agent: SOURCE_ROOT ?= .
replay-agent:
	@test -n "$(RECORDINGS)" || { echo "Set RECORDINGS to the controlled-evidence archive"; exit 1; }
	$(PYTHON) -I -B eval/replay_agent.py --source-root "$(SOURCE_ROOT)" --corpus-dir corpus \
		--cache-dir "$(CACHE_DIR)" --recordings "$(RECORDINGS)" --output-dir "$(OUTPUT_DIR)"

check-browser:
	$(PYTHON) -B -m tests.browser_fixture

check-performance:
	$(PYTHON) -B -m eval.index_performance

check-vectors:
	$(PYTHON) -B -m eval.index_performance --cache-dir "$(CACHE_DIR)"
