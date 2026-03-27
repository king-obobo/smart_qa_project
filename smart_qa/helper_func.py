from .logger import setup_logger
from .custom_exception import (
    AuthenticationError, RateLimitExceeded, InvalidRequest,
    ServerError, ResourceNotFoundException
    
)
from tenacity import RetryCallState
from google.genai.errors import APIError

logger = setup_logger(__name__)


def handle_max_retries(retry_state: RetryCallState):
    """Callback executed when all retries have failed."""
    # The final exception raised is stored in retry_state.outcome.exception()
    last_exception = retry_state.outcome.exception()
    
    # Raise your specific custom exception based on the last underlying error
    if not isinstance(last_exception, APIError):
        raise last_exception
    
    
    status_code = last_exception.status_code
    
    # Log the failure
    logger.error(f"Failed after max retries (3 attempts). Last error: {type(last_exception).__name__}: {last_exception}")
    
    if status_code == 401:
        raise AuthenticationError("API key is invalid or unauthorized.") from last_exception
    
    elif status_code == 404:
        raise ResourceNotFoundException("The requested resource (e.g., model) was not found.") from last_exception
    
    elif status_code == 429:
        raise RateLimitExceeded("API rate limit exceeded, even after retrying.") from last_exception
    
    elif 400 <= status_code < 500:
        raise InvalidRequest(f"Invalid API request (Status {status_code}). Check your prompt/config.") from last_exception
    
    elif 500 <= status_code < 600:
        raise ServerError("LLM API failed after maximum retries due to a server or transient error.") from last_exception
    
    raise last_exception