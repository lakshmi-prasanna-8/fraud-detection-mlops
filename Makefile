.PHONY: install train evaluate serve test lint clean mlflow

install:
	pip install -r requirements.txt

train:
	python -m model.train

evaluate:
	python -m evaluation.evaluate

serve:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest tests/ -v --asyncio-mode=auto

mlflow:
	mlflow ui --port 5000

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	rm -rf .pytest_cache
