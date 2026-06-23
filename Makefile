.PHONY: install dev test demo run lint

install:
	pip install -r requirements.txt

dev:
	pip install -e ".[dev]"

test:
	pytest -q

# Offline demo (scripted model — no keys, no network).
demo:
	python -m scripts.demo

# Ask one question:  make run Q="What is a ReAct agent?"
run:
	python -m app.agent "$(Q)"

lint:
	ruff check app tests
