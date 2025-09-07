install:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

train:
	python src/train.py

run:
	uvicorn api.main:app --reload

test:
	pytest -q
