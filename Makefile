.PHONY: ci lint format test

# CI と同じ内容をローカルで全部回す（初回は uv sync で依存を入れる）
ci: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -q
