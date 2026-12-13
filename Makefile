.PHONY: install test train serve
install:
	pip install -r requirements.txt
test:
	pytest -q
train:           ## index catalogue, evaluate retrievers + LambdaMART (5-fold CV), save artifacts
	python scripts/run_experiment.py --config configs/default.yaml --out results
serve:
	uvicorn search.api:app --app-dir src --port 8001
