import pytest
from unittest.mock import AsyncMock, patch
import httpx
from chatbot import ChatbotService, Settings

# Define mock settings for testing
TEST_SETTINGS = Settings(
    ollama_url="http://mock-ollama:11434",
    ollama_model="tinyllama-mocked"
)

@pytest.mark.asyncio
async def test_generate_response_success():
    """
    Verifies that generate_response returns the text, parses json, 
    and handles first-time session configuration correctly.
    """
    service = ChatbotService(settings_instance=TEST_SETTINGS)
    
    # Define mock response from Ollama API
    mock_json = {
        "response": "Hello from TinyLlama!",
        "context": [1, 2, 3, 4]
    }
    mock_resp = httpx.Response(status_code=200, json=mock_json)
    
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp
        
        reply = await service.generate_response("Hi there", session_id="session-1")
        
        assert reply == "Hello from TinyLlama!"
        # Check that context has been saved in service sessions memory
        assert service.sessions["session-1"] == [1, 2, 3, 4]
        
        # Verify mock endpoint call args
        mock_post.assert_called_once()
        call_args = mock_post.call_args[1]
        assert call_args["json"]["prompt"] == "Hi there"
        assert call_args["json"]["model"] == "tinyllama-mocked"
        assert "context" not in call_args["json"]

@pytest.mark.asyncio
async def test_generate_response_preserves_context():
    """
    Verifies that when a session ID is reused, the previously received 
    context token array is injected in the next request.
    """
    service = ChatbotService(settings_instance=TEST_SETTINGS)
    # Populate existing session memory
    service.sessions["session-2"] = [1, 2, 3, 4]
    
    mock_json = {
        "response": "Continuing discussion",
        "context": [1, 2, 3, 4, 5, 6]
    }
    mock_resp = httpx.Response(status_code=200, json=mock_json)
    
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp
        
        await service.generate_response("Tell me more", session_id="session-2")
        
        # Check context updated
        assert service.sessions["session-2"] == [1, 2, 3, 4, 5, 6]
        
        # Check context injected
        call_args = mock_post.call_args[1]
        assert call_args["json"]["context"] == [1, 2, 3, 4]

@pytest.mark.asyncio
async def test_generate_response_connection_error():
    """
    Verifies that standard httpx ConnectError maps to Python's ConnectionError.
    """
    service = ChatbotService(settings_instance=TEST_SETTINGS)
    
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        # Simulate connection error (Ollama is offline)
        mock_post.side_effect = httpx.ConnectError("Connection refused", request=None)
        
        with pytest.raises(ConnectionError) as exc_info:
            await service.generate_response("Hello")
            
        assert "Ensure Ollama is installed and running" in str(exc_info.value)

@pytest.mark.asyncio
async def test_generate_response_timeout_error():
    """
    Verifies that timeout exceptions map to Python's TimeoutError.
    """
    service = ChatbotService(settings_instance=TEST_SETTINGS)
    
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = httpx.TimeoutException("Read timeout", request=None)
        
        with pytest.raises(TimeoutError) as exc_info:
            await service.generate_response("Hello")
            
        assert "request to the Ollama model timed out" in str(exc_info.value)

def test_clear_session():
    """
    Verifies that session memory cleanup functions correctly.
    """
    service = ChatbotService(settings_instance=TEST_SETTINGS)
    service.sessions["temp-session"] = [9, 8, 7]
    
    # Success clear
    assert service.clear_session("temp-session") is True
    assert "temp-session" not in service.sessions
    
    # Missing session clear returns False
    assert service.clear_session("non-existent") is False
