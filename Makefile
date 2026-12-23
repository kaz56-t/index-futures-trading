.PHONY: ci lint format test

# CI と同じ内容をローカルで全部回す
ci: lint test

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest -q
