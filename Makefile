# ─────────────────────────────────────────────────────────────
# Makefile — Pipeline ML Algerian Forest Fires
# Uso: make train | make validate | make pipeline | make test
# ─────────────────────────────────────────────────────────────

.PHONY: install train validate pipeline test lint all

## Instala las dependencias del proyecto
install:
	pip install -r requirements.txt

## Entrena el modelo y guarda model.pkl
train:
	python src/train.py

## Evalúa model.pkl contra el quality gate (RMSE y R²)
validate:
	python src/validate.py

## Ejecuta entrenamiento + validación en orden (igual al profe)
pipeline: train validate

## Pruebas unitarias con pytest
test:
	pip install pytest --quiet
	python -m pytest tests/ -v

## Lint del código
lint:
	pip install flake8 --quiet
	flake8 src/ --max-line-length=100 --ignore=E501,W503

## Flujo completo: install → lint → train → validate
all: install lint train validate
