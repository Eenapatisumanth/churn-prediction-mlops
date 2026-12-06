.PHONY: install train serve test lint docker

install:
	pip install -r requirements-dev.txt

train:
	python -m churn.train

serve:
	uvicorn churn.serve:app --reload --port 8000

test:
	pytest -q

lint:
	ruff check churn tests

docker:
	docker build -t churn-api .
