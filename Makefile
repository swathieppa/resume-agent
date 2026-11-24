# Developer and CI commands: ONE definition used by both, so "works on my machine" and "passes in CI"
# cannot drift apart. In CI, pass the interpreter explicitly:  make ci PY=python
PY ?= .venv/bin/python
COV_MIN ?= 98

.PHONY: install lint test cov snapshots audit docker-smoke ci

install:        ## create .venv and install runtime + dev dependencies
	python3 -m venv .venv
	$(PY) -m pip install -r requirements-dev.txt

lint:           ## static checks (ruff)
	$(PY) -m ruff check .

test:           ## the full test suite
	$(PY) -m pytest -q

cov:            ## tests with coverage; fails below COV_MIN percent
	$(PY) -m pytest -q --cov=app --cov-report=term-missing --cov-fail-under=$(COV_MIN)

snapshots:      ## regenerate API-contract snapshots after an INTENDED API change (then review the diff!)
	UPDATE_SNAPSHOTS=1 $(PY) -m pytest -q tests/test_contract.py

audit:          ## scan the runtime dependencies for known vulnerabilities
	$(PY) -m pip_audit -r requirements.txt

docker-smoke:   ## build the image, run it as a hardened container, smoke-test it
	$(PY) -m scripts.container_smoke

ci: lint cov    ## what CI runs first
