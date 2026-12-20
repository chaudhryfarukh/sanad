.PHONY: install lint format typecheck test check eval run fixtures screenshot docker

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest -q

check: lint typecheck test

eval:
	uv run python scripts/eval_retrieval.py

run:
	uv run sanad

# Rebuilds eval/corpus/*.docx and *.pdf from eval/sources (needs Chromium).
fixtures:
	uv run python scripts/build_fixtures.py

# Needs a running server (make run) and Playwright installed globally.
screenshot:
	NODE_PATH="$$(npm root -g)" node scripts/screenshot.cjs http://127.0.0.1:8000

docker:
	docker compose up --build
