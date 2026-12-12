.PHONY: install test lint eval bench run data docker
install: ; pip install -e ".[dev]"
test: ; LLM_OFFLINE=1 pytest -q
lint: ; ruff check src tests
eval: ; LLM_OFFLINE=1 python -m finagent.evaluate
bench: ; python -m finagent.bench --llm-ms 100
run: ; uvicorn finagent.api:app --reload
data: ; python -m finagent.data_gen --out data
docker: ; docker build -t finagent-research . && docker run --rm -p 8000:8000 --env-file .env finagent-research
