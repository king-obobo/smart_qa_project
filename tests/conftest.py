import pytest
from unittest.mock import MagicMock, patch
from smart_qa.client import LLMClient

@pytest.fixture
def mock_genai_client():
    """Mock google.genai.Client and return a fake client."""
    with patch("smart_qa.client.genai.Client") as MockClient:
        mock_client = MagicMock()
        MockClient.return_value = mock_client

        # Mock chat session
        mock_chat = MagicMock()
        mock_chat.send_message.return_value.text = "mock_result"

        # Create chat session for creation
        mock_client.chats.create.return_value = mock_chat

        yield mock_client
