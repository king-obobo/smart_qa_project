import pytest
from unittest.mock import patch, MagicMock
import json
from smart_qa.client import LLMClient
from smart_qa.custom_exception import (
    AuthenticationError, ResourceNotFoundException
)


# We start with the initializations firdt with key and second without key
def test_init_success(mock_genai_client):
    client = LLMClient(api_key="abc123")
    assert client.api_key == "abc123"
    assert client.client == mock_genai_client


def test_init_no_api_key():
    with pytest.raises(AuthenticationError):
        LLMClient(api_key=None)



def test_load_file_success(tmp_path, mock_genai_client):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("hello world")

    client = LLMClient(api_key="key")
    content = client.load_file(str(test_file))

    assert content == "hello world"
    
    
def test_load_file_error(tmp_path, mock_genai_client):
    test_file = "wrong_path.txt"
    client = LLMClient(api_key="key")
    
    with pytest.raises(ResourceNotFoundException):
        client.load_file(test_file)
        

def test_load_file_error(tmp_path, mock_genai_client):
    test_file = tmp_path / "sample.txt"
    test_file = "wrong_path.txt"
    client = LLMClient(api_key="key")
    
    with pytest.raises(ResourceNotFoundException):
        client.load_file(test_file)
        

def test_load_file_oserror(tmp_path):
    # Create a dummy file path
    file_path = tmp_path / "dummy.txt"

    # Create the file so that is_file() returns True
    file_path.write_text("sample")

    client = LLMClient(api_key="key")

    with patch("builtins.open", side_effect=OSError("Fake I/O error")):
        with pytest.raises(OSError) as excinfo:
            client.load_file(str(file_path))

    assert "I/O Error" in str(excinfo.value)
    
    
def test_generate_chat_configs(mock_genai_client):
    client = LLMClient(api_key="key")

    config = client._generate_chat_configs("Hello")

    assert config.system_instruction == "Hello"


def test_send_first_message_with_context(tmp_path, mock_genai_client):
    # create sample file
    p = tmp_path / "data.txt"
    p.write_text("My context")

    client = LLMClient(api_key="key")
    response = client.send_first_message_with_context(str(p))

    assert response == "mock_result"
    mock_genai_client.chats.create.return_value.send_message.assert_called_once()


def test_get_response(mock_genai_client):
    client = LLMClient(api_key="key")
    result = client.get_response("Hello LLM")

    assert result == "mock_result"
    mock_genai_client.chats.create.return_value.send_message.assert_called_with("Hello LLM")


def test_summarize_first_call(mock_genai_client):
    client = LLMClient(api_key="key")
    result = client.summarize()

    assert result == "mock_result"


def test_summarize_cache(mock_genai_client):
    client = LLMClient(api_key="key")
    client.chat_history["summarize_session_context"] = "cached"

    assert client.summarize() == "cached"

def test_ask_not_cached(mock_genai_client):
    client = LLMClient(api_key="key")
    result = client.ask("What is this?")
    assert result == "mock_result"


def test_ask_cached(mock_genai_client):
    client = LLMClient(api_key="key")
    client.chat_history["QA__what is this?"] = "cached answer"

    result = client.ask("What is this?")
    assert result == "cached answer"


FAKE_JSON_RESPONSE = """json
{
    "People": ["John"],
    "Dates": ["2025-01-01"],
    "Locations": ["Lagos"]
}
"""

def test_extract_entities(mock_genai_client):
    # override mock result with JSON
    mock_genai_client.chats.create.return_value.send_message.return_value.text = FAKE_JSON_RESPONSE

    client = LLMClient(api_key="key")
    parsed = client.extract_entities()

    assert parsed["People"] == ["John"]
    assert parsed["Locations"] == ["Lagos"]
    

def test_extract_entities_cached(mock_genai_client):
    # override mock result with JSON
    client = LLMClient(api_key="key")
    client.chat_history["extract_entities_session_context"] = "cached answer"

    result = client.extract_entities()
    assert result == "cached answer"


def test_parse_json_failure(mock_genai_client):
    client = LLMClient(api_key="key")

    with pytest.raises(ValueError):
        client.parse_json("NO JSON HERE")


def test_clear_cache(mock_genai_client):
    client = LLMClient(api_key="key")
    client.chat_history["x"] = "y"

    client.clear_cache()
    assert client.chat_history == {}


def test_save_output(tmp_path):
    client = LLMClient(api_key="key")
    client.chat_history = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"}
        ]
    }

    save_path = tmp_path / "nested" / "chat.json"

    # Act
    client.save_output(save_path)

    # Assert 1: File exists
    assert save_path.exists()

    # Assert 2: Directory exists
    assert save_path.parent.exists()

    # Assert 3: File contains valid JSON
    with open(save_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Assert 4: Saved data matches chat_history exactly
    assert data == client.chat_history
    
    
def test_save_output_exception(tmp_path):
    client = LLMClient(api_key="key")
    client.chat_history = {"a": 1}

    save_path = tmp_path / "folder" / "bad.json"

    with patch("builtins.open", side_effect=Exception("Write failure")):
        with pytest.raises(Exception) as excinfo:
            client.save_output(save_path)

    assert "Write failure" in str(excinfo.value)