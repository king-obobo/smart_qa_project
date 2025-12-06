

class LLMApiError(Exception):
    """Custom exception for LLM API errors."""
    pass


class ResourceNotFoundException(LLMApiError):
    """Exception raised when a requested resource is not found."""
    pass


class AuthenticationError(LLMApiError):
    """Exception raised for authentication failures."""
    pass


class ServerError(LLMApiError):
    """Exception raised for server-side errors (5xx)."""
    pass

class InvalidRequest(LLMApiError):
    """Exception raised for invalid API requests."""
    pass


class RateLimitExceeded(LLMApiError):
    """Exception raised when rate limits are exceeded."""
    pass