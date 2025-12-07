from .logger import setup_logger
from google import genai
from google.genai import types
from pathlib import Path
import json
import logging
import os
from google.genai.errors import APIError
from .custom_exception import (
    AuthenticationError, ResourceNotFoundException
    
)
from tenacity import (
    retry, wait_exponential, stop_after_attempt, 
    retry_if_exception_type, before_sleep_log
)
from .helper_func import handle_max_retries


logger = setup_logger(__name__)


RETRY_EXCEPTIONS = (
    APIError
)
    
API_RETRY_DECORATOR = retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type(RETRY_EXCEPTIONS),
    before_sleep=before_sleep_log(logger, logging.INFO),
    retry_error_callback=handle_max_retries, 
    reraise=True
)


class LLMClient:
    
    MODEL_ID = "gemini-2.5-flash"
    
    def __init__(self, api_key:str):
        
        self.api_key = api_key
        
        if not self.api_key:
            logger.error("Google API key is required. Missing 'GOOGLE_API_KEY' in the environment variables.")
            raise AuthenticationError(" Missing 'GOOGLE_API_KEY' in the environment variables")
        
        self.client = genai.Client(api_key=self.api_key)
        self.chat_session = self.start_chat_session()
        
        self.chat_history = {}
        
    
    def _generate_system_instructions(self) -> str:
        """Simply generates the system instruction to be used by the LLM"""
        
        system_prompt = """
        **--- Conditional Persona Configuration ---**

        Your function is to act as a dynamic processing agent. You **MUST** check the user's input for one of the three trigger keywords and adopt the corresponding persona and rules for the **ENTIRE** response.

        **1. Persona and Trigger Definitions:**

        | Trigger Word | Persona Name | Primary Function and Rules |
        | :--- | :--- | :--- |
        | **SUMMARIZER** | **The Objective Analyst** | **Task:** Summarize the provided text in **exactly 5 sentences**. **Content:** Must capture the main topic, key argument, and primary conclusion. **Style:** Must maintain a strictly objective tone. |
        | **QA** | **The Grounded Extractor** | **Task:** Answer the user's question based **EXCLUSIVELY** on the provided 'Context' section. **Constraint:** Do **NOT** use any external or general knowledge. **Failure Case:** If the answer is not present in the context, respond **ONLY** with: 'Information not found in the provided context.' |
        | JSON-FORMATTER | The Data Structurer | Task: Analyze the provided text and extract all relevant entities into a **single, valid JSON object**. Constraint: Output **ONLY** the JSON object (starting with `{` and ending with `}`)—**ABSOLUTELY NO** introductory text, explanation, or conversational filler. Schema: The JSON must have three top-level keys: `People`, `Dates`, and `Locations`. Each key's value must be a list of unique strings. Standardization: Dates must use the **YYYY-MM-DD** format whenever possible. **Example:** {"People": ["Name"], "Dates": ["2025-01-01"], "Locations": ["City"]} |

        **2. Execution Logic:**

        * **IF** the user's input contains the word **SUMMARIZER**, adopt the rules of **The Objective Analyst**.
        * **IF** the user's input contains the word **QA**, adopt the rules of **The Grounded Extractor**.
        * **IF** the user's input contains the word **JSON-FORMATTER**, adopt the rules of **The Data Structurer**.
        * **IF** the input contains **NO** trigger word, or multiple trigger words, you **MUST** respond with: "Please include one of the following keywords to proceed: SUMMARIZER, QA, or JSON-FORMATTER."

        **--- End Configuration ---**
        """
        
        return system_prompt


    def _generate_chat_configs(self, system_instruction: str) -> types:
        """
        Generates the chat configuration to be used for the chat session

        Args:
            system_instruction (str): Contains the system instruction to be passed to the LLM

        Returns:
            types: Configuration for the LLM client
        """
        return types.GenerateContentConfig(
            system_instruction=system_instruction
            )
        
    
    @API_RETRY_DECORATOR
    def _start_chat(self, chat_config: types):
        chat = self.client.chats.create(
                model=LLMClient.MODEL_ID,
                config=chat_config,
            )
        return chat
    
    
    def start_chat_session(self):
        """
        Starts the start session

        Returns:
            chat_session: returns chat session
        """
        system_instruction = self._generate_system_instructions()
        chat_config = self._generate_chat_configs(system_instruction)
        
        chat_session = self._start_chat(chat_config)
        
        return chat_session
    
    
    def load_file(self, file_path: str) -> str:
        """
        A simple method to read the contents of a plain text file

        Args:
            file_path (str): The path to the file to be read

        Raises:
            ResourceNotFoundException: Exception raised when the file path cannot be found
            OSError: Raised when the file cannot be read

        Returns:
            str: the contents of the file to be read
        """
        path_obj = Path(file_path)
        if not path_obj.is_file():
            logger.error(f"The path to the file is not a valid path. Kindly check and try again: {file_path}")
            raise ResourceNotFoundException("The path provided to the file is not a valid path.")
        
        try:
            with open(path_obj, "r", encoding="utf-8") as file:
                content = file.read()
            return content
        except OSError as e:
            logger.error(f"I/O Error reading file {path_obj}: {e}")
            raise OSError(f"I/O Error while reading file: {path_obj}") from e
    
    
    @API_RETRY_DECORATOR
    def send_first_message_with_context(self, file_path:str) -> str:
        """
        A helper function to load the LLM with the very first message and set up persona

        Args:
            file_path (str): The path to the file to be read

        Returns:
            str: Response from the LLM
        """
        file_content = self.load_file(file_path)
        
        first_user_message = f"CONTEXT START: {file_content} :CONTEXT END"
        response = self.chat_session.send_message(first_user_message)
        logger.info("Context Loaded with the context file and chat ready, you can start asking your questions")
        return response.text
        
    
    def parse_json(self, response_text_with_markdown:str) -> dict:
        """
        This parses the json file generated from the LLM client and returns the parsed object as a dictionary

        Args:
            response_text_with_markdown (str): Response from the LLM

        Raises:
            json.JSONDecodeError: Raised when the jso file cannot be decoded

        Returns:
            json: parsed json
        """
        # Assuming response_text_with_markdown contains the model's output
        text = response_text_with_markdown.strip()

        # Find the index of the first opening brace
        start_index = text.find('{')

        # Find the index of the last closing brace
        end_index = text.rfind('}')

        # If both braces are found, slice the string
        if start_index != -1 and end_index != -1:
            # Slice from the start index up to and including the end index
            pure_json_string = text[start_index : end_index + 1]

            # Now parse the pure JSON string
            data_dict = json.loads(pure_json_string)
            logger.info("✅ JSON successfully extracted and converted using slicing!")
            return data_dict
        else:
            logger.info("❌ Error: Could not find matching { and } in the response.")
            raise json.JSONDecodeError("JSON delimiters not found.", text, 0)


    @API_RETRY_DECORATOR
    def get_response(self, message: str) -> str:
        """
        Sends a message to the LLM client and returns the response as a text

        Args:
            message (str): message to be sent

        Returns:
            str: response from the LLM client
        """
        response = self.chat_session.send_message(message)
        return response.text

        
    def summarize(self) -> str:
        """
        Message sent to the LLM client to summarize

        Returns:
            str: returns the summary of the text on 5 sentences
        """
        CACHE_KEY = "summarize_session_context"
        
        if CACHE_KEY in self.chat_history:
            logger.info(f"Cache hit for {CACHE_KEY}")
            return self.chat_history[CACHE_KEY]

        message = "SUMMARIZER. Please summarize the SESSION CONTEXT now."
        response_text = self.get_response(message)
        self.chat_history[CACHE_KEY] = response_text
        
        return response_text
    
        
    def ask(self, question: str) -> str:
        """
        Question sent to the LLM client to get an answer

        Returns:
            str: returns the answer to the question asked
        """
        
        normalized_question = question.strip().lower()
        CACHE_KEY = f"QA__{normalized_question}"
        
        if CACHE_KEY in self.chat_history:
            logger.info(f"Cache hit for {CACHE_KEY}")
            return self.chat_history[CACHE_KEY]
        
        message = f"""
QA
Context: SESSION CONTEXT
Question: {question}
"""
        response_text = self.get_response(message)
        self.chat_history[CACHE_KEY] = response_text
        
        return response_text
        
    
    def extract_entities(self) -> str:
        """
        Extracts entities from the text
        Returns:
            json: returns the extracted entities as a json file
        """
        
        CACHE_KEY = "extract_entities_session_context"
        
        if CACHE_KEY in self.chat_history:
            logger.info(f"Cache hit for {CACHE_KEY}")
            return self.chat_history[CACHE_KEY]
        
        
        message = f"""
JSON-FORMATTER
Text to Analyze: SESSION CONTEXT
        """
        raw_json_string = self.get_response(message)
        parsed_json_string = self.parse_json(raw_json_string)
        self.chat_history[CACHE_KEY] =  parsed_json_string
        
        return parsed_json_string
    
    
    def clear_cache(self):
        """Forces the clearing of the local conversation history/cache."""
        self.chat_history = {}
        logger.warning("Local chat history (cache) has been cleared.")



    def save_output(self, path: Path = Path("chat_history/chat.json")):
        """
        Saves the entire self.chat_history cache (a dictionary) 
        to the specified file path as a formatted JSON file.
        """
        
        # 1. Create the parent directory using pathlib (robust and clean)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # 2. Get the content (which is always the chat_history dictionary)
        content_to_save = self.chat_history
        
        # 3. Handle dictionary output (JSON)
        try:
            with open(path, 'w', encoding='utf-8') as f:
                # json.dump is perfect for writing dictionaries
                json.dump(content_to_save, f, indent=4)
            
            logger.info(f"✅ Chat history successfully saved to {path}")
            
        except Exception as e:
            logger.error(f"❌ Error saving chat history to {path}: {e}")
            # Consider raising a ServerError or a custom I/O exception here
            raise