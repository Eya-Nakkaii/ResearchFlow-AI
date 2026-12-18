
import requests
from groq import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

# Retried: connectivity hiccups, timeouts, provider-side 5xx, and rate
# limiting - all transient and worth one more attempt.
# Never retried here (left to raise immediately): AuthenticationError
# (bad key - retrying wastes 3x the time for the same failure),
# BadRequestError (malformed request, e.g. invalid JSON schema - the
# evaluator already has its own dedicated retry loop for that specific
# case in evaluator.py), PermissionDeniedError, NotFoundError.
GROQ_RETRYABLE = (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)

# The Tavily SDK does not expose a dedicated "connection error" type; it
# lets requests' own network exceptions propagate. Its own typed errors
# (InvalidAPIKeyError, MissingAPIKeyError, BadRequestError,
# UsageLimitExceededError) are definitive and must not be retried.
TAVILY_RETRYABLE = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)


def groq_retry():
    return retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(GROQ_RETRYABLE),
    )


def tavily_retry():
    return retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(TAVILY_RETRYABLE),
    )
