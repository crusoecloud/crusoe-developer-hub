.PHONY: ensure-uv install install-dev lint test format build clean

PYTHON_VERSION := 3.13
UV_VERSION := 0.11.14

ensure-uv:
	@command -v uv >/dev/null 2>&1 || { \
		echo "Installing uv $(UV_VERSION)..."; \
		curl -LsSf https://astral.sh/uv/$(UV_VERSION)/install.sh | sh; \
	}

install: ensure-uv
	uv python install $(PYTHON_VERSION)
	uv sync

install-dev: ensure-uv
	uv python install $(PYTHON_VERSION)
	uv sync --dev

lint:
	uv run ruff check src

test:
	uv run pytest tests -q

format:
	uv run ruff format src
	uv run ruff check --fix src

build: clean
	uv build

clean:
	rm -rf dist build .pytest_cache
