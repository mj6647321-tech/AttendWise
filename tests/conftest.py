import importlib
from concurrent.futures import Future
from contextlib import closing
from unittest.mock import Mock

import pytest

from core import service
from storage import database


@pytest.fixture
def appointment():
    return {
        "Age": 28,
        "LeadDays": 20,
        "Weekday": 2,
        "BookingHour": 10,
        "PriorAppointments": 5,
        "PriorNoShows": 2,
        "Scholarship": 0,
    }


@pytest.fixture
def db_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "attendwise.db")
    database.initialize_database()

    def query(sql, parameters=()):
        with closing(database.connect_db()) as connection:
            return [dict(row) for row in connection.execute(sql, parameters)]

    return query


@pytest.fixture
def flask_app(db_rows):
    # app.py initializes the database on import.
    return importlib.import_module("app").app


@pytest.fixture
def client(flask_app):
    return flask_app.test_client()


@pytest.fixture
def inline_executor(monkeypatch):
    def submit(function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except Exception as error:
            future.set_exception(error)
        return future

    executor = Mock(spec_set=["submit"])
    executor.submit.side_effect = submit
    monkeypatch.setattr(service, "executor", executor)
    return executor


@pytest.fixture
def ai_result():
    return {
        "source": "AI",
        "probability": 0.72,
        "model_version": "1.0",
        "latency_ms": 12.5,
    }


@pytest.fixture
def mock_ai(monkeypatch, inline_executor, ai_result):
    predict = Mock(side_effect=lambda data: ai_result.copy())
    monkeypatch.setattr(service, "get_adapter", lambda: Mock(predict=predict))
    return predict
