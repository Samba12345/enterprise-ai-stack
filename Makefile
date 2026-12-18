.PHONY: help up up-bifrost up-vllm down logs ps seed ui simulate eval test lint

PYTHON ?= python3
COMPOSE ?= docker compose

help:
	@echo "Enterprise AI Stack — Available Commands"
	@echo "  make up          Start core stack (Postgres+pgvector, Redis, Mock-LLM, LiteLLM, OTel, Tempo, Prometheus, Loki, Grafana)"
	@echo "  make up-bifrost  Start core stack + optional Go Bifrost gateway profile"
	@echo "  make up-vllm     Start core stack + optional vLLM GPU model server profile"
	@echo "  make down        Stop and remove all stack containers"
	@echo "  make ps          Show container status"
	@echo "  make logs        Tail container logs"
	@echo "  make seed        Seed Hybrid RAG corpus, ACL policies, and sample temporal memory"
	@echo "  make ui          Launch L10 Control Plane & Web UI on http://localhost:8080"
	@echo "  make simulate    Run all 10 end-to-end simulation scenarios"
	@echo "  make eval        Run L8 DeepEval CI quality gate"
	@echo "  make test        Run all standalone unit & integration tests"
	@echo "  make lint        Run ruff and mypy checks"

up:
	$(COMPOSE) up -d --build
	@echo "Stack started. Grafana: http://localhost:3000 | Gateway: http://localhost:4000 | Mock-LLM: http://localhost:8001"

up-bifrost:
	$(COMPOSE) --profile bifrost up -d --build

up-vllm:
	$(COMPOSE) --profile vllm up -d --build

down:
	$(COMPOSE) --profile bifrost --profile vllm down

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f --tail=100

seed:
	$(PYTHON) -m stack.l4_rag.seed

ui:
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload

simulate:
	$(PYTHON) -m app.simulator

eval:
	@if $(PYTHON) -m pytest --version >/dev/null 2>&1; then \
		$(PYTHON) -m pytest stack/l8_evals -v; \
	else \
		$(PYTHON) -m unittest discover -s stack/l8_evals -t . -p "test_*.py" -v; \
	fi

test:
	@if $(PYTHON) -m pytest --version >/dev/null 2>&1; then \
		$(PYTHON) -m pytest -v; \
	else \
		$(PYTHON) -m unittest discover -s infra -t . -p "test_*.py" -v && \
		$(PYTHON) -m unittest discover -s stack -t . -p "test_*.py" -v && \
		$(PYTHON) -m unittest discover -s app -t . -p "test_*.py" -v; \
	fi

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy stack app infra/mock_llm
