.PHONY: check api demo test smoke train evaluate data

check:
	python check_repo_structure.py

data:
	python scripts/prepare_data.py

smoke:
	python scripts/smoke_test.py

train:
	python scripts/train_model.py

train-quick:
	python scripts/train_model.py --quick

evaluate:
	python scripts/evaluate_model.py

api:
	uvicorn src.ddi_risk_explorer.api.main:app --reload --host 0.0.0.0 --port 8000

demo:
	python -m src.ddi_risk_explorer.demo.app

test:
	pytest -q tests/

docker-up:
	cd deployment && docker-compose up --build

docker-down:
	cd deployment && docker-compose down
