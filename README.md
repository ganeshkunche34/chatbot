# FastAPI Chatbot API for local Ollama (TinyLlama)

This is a clean, production-ready, and modular Python backend API built with FastAPI that connects to a locally running Ollama instance hosting the `tinyllama` model.

## Features
- **FastAPI Framework**: Fast, asynchronous web API with automatic documentation (Swagger UI).
- **Local Ollama Integration**: Connects to the local Ollama instance (`http://localhost:11434`) to run prompts.
- **Conversation Memory**: Supports session-based context retention using Ollama's native context parameter, allowing the chatbot to remember past conversations under a specific `session_id`.
- **CORS Enabled**: Configured CORS middleware to allow cross-origin requests from any frontend application.
- **Logging**: Configured request and response logging for transparency and debugging.
- **Environment Variables**: Dynamically configurable port, URL, and model name using environment variables (managed via Pydantic Settings).
- **Unit Tests**: Full test suite verifying success paths, error states, and session memory using `pytest` and `AsyncMock`.
- **Docker Support**: Containerized configuration with a `Dockerfile` and `docker-compose.yml`.

---

## Project Structure
```text
sriii/
├── main.py              # FastAPI Application entry point (routing, CORS, middleware, logging)
├── chatbot.py           # Core ChatbotService class & configuration settings
├── test_chatbot.py      # Async unit test suite (pytest)
├── requirements.txt     # Python project dependencies
├── Dockerfile           # Docker image definition
├── docker-compose.yml   # Multi-container Compose profile
└── README.md            # Installation & usage guide
```

---

## Prerequisites
1. **Python 3.8+** (Recommended: Python 3.12)
2. **Ollama** running locally on your system.
3. **TinyLlama Model** loaded. You can install it using:
   ```bash
   ollama pull tinyllama
   ```

---

## Installation & Setup

1. **Clone or copy the files** to your project directory.
2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   # On Windows (cmd/powershell):
   .\venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application

Start the FastAPI application using **Uvicorn**:
```bash
uvicorn main:app --reload
```
This runs the development server on `http://127.0.0.1:8000`.

### Verifying the Installation
Open your browser and navigate to:
- **API Documentation**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) (Interactive Swagger UI)
- **Health Check**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

---

## API Documentation

### 1. Health Check
- **Endpoint**: `GET /`
- **Description**: Verifies API is running and prints active Ollama configurations.
- **Response**:
  ```json
  {
    "status": "healthy",
    "service": "Ollama TinyLlama Chatbot API",
    "ollama_url": "http://localhost:11434",
    "configured_model": "tinyllama"
  }
  ```

### 2. Chat Completions
- **Endpoint**: `POST /chat`
- **Headers**: `Content-Type: application/json`
- **Request Body**:
  ```json
  {
    "message": "Explain list comprehension in Python.",
    "session_id": "session_1234"
  }
  ```
- **Response Body**:
  ```json
  {
    "response": "List comprehension in Python is a concise way to create lists...",
    "session_id": "session_1234",
    "model": "tinyllama"
  }
  ```

### 3. Clear Chat Session Memory
- **Endpoint**: `DELETE /chat/session/{session_id}`
- **Description**: Clears context memory for a given session.
- **Response Body**:
  ```json
  {
    "message": "Successfully cleared session memory for session: session_1234"
  }
  ```

---

## Environment Variables (`.env`)

You can customize settings by creating a `.env` file in the root directory:
```env
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=tinyllama
```

---

## Running Tests

Run the test suite using `pytest`:
```bash
pytest test_chatbot.py -v
```

---

## Running with Docker

### 1. Build and run via Docker Compose
To build the container and spin it up (configured to connect to your host's Ollama instance via `host.docker.internal`):
```bash
docker-compose up --build
```
The API will be accessible at `http://localhost:8000`.

### 2. Build and run single Docker image
```bash
# Build the image
docker build -t ollama-chatbot-api .

# Run the image, mapping localhost's Ollama address
docker run -p 8000:8000 -e OLLAMA_URL=http://host.docker.internal:11434 ollama-chatbot-api
```
