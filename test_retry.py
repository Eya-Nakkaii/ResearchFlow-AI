
import time

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError

from retry_utils import groq_retry, tavily_retry


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    # Exercise the real backoff logic without actually waiting out the
    # exponential delays (tenacity calls time.sleep under the hood).
    monkeypatch.setattr(time, "sleep", lambda seconds: None)


def make_connection_error():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return APIConnectionError(request=request)


def make_auth_error():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(401, request=request, json={"error": {"message": "invalid"}})
    return AuthenticationError("invalid api key", response=response, body=None)


def test_groq_retry_recovers_from_transient_connection_error():
    calls = {"count": 0}

    @groq_retry()
    def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise make_connection_error()
        return "ok"

    assert flaky() == "ok"
    assert calls["count"] == 3


def test_groq_retry_does_not_retry_authentication_error():
    calls = {"count": 0}

    @groq_retry()
    def always_bad_key():
        calls["count"] += 1
        raise make_auth_error()

    with pytest.raises(AuthenticationError):
        always_bad_key()
    # A wrong key fails the same way every time; retrying three times would
    # just triple the wait for an identical, non-transient failure.
    assert calls["count"] == 1


def test_groq_retry_gives_up_after_max_attempts():
    calls = {"count": 0}

    @groq_retry()
    def always_down():
        calls["count"] += 1
        raise make_connection_error()

    with pytest.raises(APIConnectionError):
        always_down()
    assert calls["count"] == 3


def test_tavily_retry_recovers_from_connection_error():
    import requests

    calls = {"count": 0}

    @tavily_retry()
    def flaky():
        calls["count"] += 1
        if calls["count"] < 2:
            raise requests.exceptions.ConnectionError("network down")
        return "ok"

    assert flaky() == "ok"
    assert calls["count"] == 2


def test_tavily_retry_does_not_retry_unrelated_errors():
    calls = {"count": 0}

    @tavily_retry()
    def bad_request():
        calls["count"] += 1
        raise ValueError("not a network error")

    with pytest.raises(ValueError):
        bad_request()
    assert calls["count"] == 1
