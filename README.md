# 🤖 LLM Context Processor (LLMClient)

An advanced Python client designed for robust, context-aware interaction with the Gemini API. This client specializes in processing large text contexts, supporting summarizing, question-answering (QA), and structured data extraction (JSON).

The client features **resilient API handling** using the `tenacity` library, **custom exception management**, and **caching** to prevent duplicate API calls and ensure stability.

---

## ✨ Features

* **Custom Personas:** Uses system instructions to enforce strict output formats: **SUMMARIZER** (5-sentence summary), **QA** (context-grounded answers), and **JSON-FORMATTER** (entity extraction).
* **API Resilience:** Implements an exponential backoff retry mechanism (up to 3 attempts) for transient errors (5xx) and rate limits (429).
* **Custom Error Mapping:** Translates low-level `APIError` status codes into specific, high-level custom exceptions (e.g., `AuthenticationError`, `RateLimitExceeded`, `ServerError`).
* **Request Caching:** Uses an internal `chat_history` dictionary with canonical keys to prevent redundant API calls for identical requests.
* **Interactive CLI:** Provides a user-friendly, menu-driven interface for easy operation.

---

## 🚀 Getting Started

### Prerequisites

1.  **Python:** Python 3.9+
2.  **API Key:** A Google AI Studio API key.

### Installation

1.  Clone the repository (or set up your project files).
2.  Install the required libraries:

    ```bash
    pip install python-dotenv google-genai tenacity click
    ```

3.  **Environment Setup:** Create a `.env` file in your project root to store your API key:

    ```bash
    # .env
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```

---

## 📖 Usage

The application can be run in a fully **interactive, menu-driven mode**.

### 1. Interactive Mode

Run the `interactive_ui.py` script. It will automatically load the configured context file (`DEFAULT_CONTEXT_FILE`) and present a menu.

```bash
python interactive_ui.py
```

#### Interactive Menu Options:
| Choice | Function | Description |
| :---: | :--- | :--- |
| **1** | Summarize Context | Generates a 5-sentence summary using the **SUMMARIZER** persona. |
| **2** | Ask Question | Prompts the user for a question, answered strictly using the loaded context (**QA** persona). |
| **3** | Extract Entities | Extracts People, Dates, and Locations into a structured **JSON** object. |
| **4** | Clear Local Cache | Deletes all items from the in-memory `chat_history` dictionary. |
| **5** | Save chat history | Saves the chat History to a json file. |
| **6** | Exit | Closes the application. |


### 2. Core API Methods (For Integration)
The LLMClient class provides the following public methods for direct use in other Python applications:
| Method | Purpose | Returns |
| :--- | :--- | :--- |
| `LLMClient(api_key)` | Initializes the client. | `LLMClient` instance |
| `send_first_message_with_context(path)` | Loads a file and sets it as the persistent chat context. | `str` (first model response) |
| `summarize()` | Retrieves a cached or fresh 5-sentence summary of the context. | `str` |
| `ask(question)` | Retrieves a cached or fresh QA response based on the context. | `str` |
| `extract_entities()` | Retrieves a cached or fresh JSON object of entities. | `dict` |
| `clear_cache()` | Resets the internal `self.chat_history` cache. | `None` |
| `save_output(path: Path)` | Saves the entire `self.chat_history` cache to a specified path as a JSON file. | `None` |

### 3. Project Structure
```
smart_qa_project/
├── smart_qa/
│   ├── __init__.py
│   ├── client.py          # The LLMClient class (with caching logic)
│   ├── logger.py 
│   └── custom_exceptions.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py        # Fixtures (mock client)
│   ├── test_client.py     # Tests for caching and error handling
├── Data/
│    └── sample.txt
├── main.py                 # CLI with argparse/click
├── interactive_ui.py       # Interactive UI        
├── pyproject.toml
├── poetry.lock            # Locked dependencies
├── .gitignore
└── README.md
```

### 4.Advanced CLI Usage
The summarize Command 📝

| Action | Command |
| --- | --- |
| **Get Summary** | `python main.py summarize --file path/to/report.txt` |
| **Clear Cache & Save** | `python main.py summarize --file path/to/report.txt --clear-cache --save output/summary.txt` |

The ask Command (QA) ❓

| Action | Command |
| --- | --- |
| **Ask Question** | `python main.py ask --file path/to/article.txt -q "What was the closing date of the project?"` |
| **Save Answer** | `python main.py ask --file path/to/article.txt --question "Who is the primary contact?" --save answers/contact.txt` |

The extract-entities Command (JSON)
| Action | Command |
| --- | --- |
| **Extract to Screen** | `python main.py extract-entities --file path/to/meeting_notes.txt` |
| **Extract and Save JSON** | `python main.py extract-entities --file path/to/doc.txt --save output/entities.json` |

### 5. Types of files we can Load
For now, this LLMClient class only supports plain text files (.txt, .md, .json, .py)