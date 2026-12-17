.PHONY: install run test lint migrate collectstatic check

install:
	python -m pip install -e ".[dev]"

run:
	python manage.py runserver

migrate:
	python manage.py migrate

collectstatic:
	python manage.py collectstatic --noinput

test:
	pytest

lint:
	ruff check src tests

check:
	python manage.py check --deploy
