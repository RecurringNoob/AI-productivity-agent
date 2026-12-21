.PHONY: help install lint fmt test cov run migrate demo serve-demo dashboard screenshots docker clean
PY ?= python

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

lint:  ## static checks (ruff)
	ruff check .

fmt:  ## apply safe autofixes
	ruff check . --fix

test:  ## run the test suite
	$(PY) -m pytest -q

cov:  ## tests with branch coverage (fails under 90%)
	$(PY) -m pytest -q --cov=src --cov-report=term-missing --cov-fail-under=90

migrate:  ## create / upgrade the database
	alembic upgrade head

run: migrate  ## start the API on :8000 (single worker, see docs/DESIGN.md)
	uvicorn src.api.main:app --reload --port 8000

demo:  ## offline end-to-end walkthrough, no API key needed
	$(PY) -m scripts.demo

serve-demo:  ## the real API on :8000 with offline stand-ins; open /docs
	$(PY) -m scripts.demo_server

dashboard:  ## React dashboard on :5173 (start `make serve-demo` first)
	cd dashboard && npm install && npm run dev

screenshots:  ## regenerate docs/images from the real app (see tools/screenshots)
	$(PY) tools/screenshots/make_screenshots.py

docker:  ## build and start with docker compose
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml agent_memory.db
