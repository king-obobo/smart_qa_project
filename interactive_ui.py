from pathlib import Path
import json
import os
from smart_qa.client import LLMClient 
from smart_qa.client import AuthenticationError
from dotenv import load_dotenv

load_dotenv() 

# --- Configuration ---
api_key=os.getenv("GOOGLE_API_KEY")
DEFAULT_CONTEXT_FILE = "Data/llm_text_test.txt"


def initialize_client_and_context() -> LLMClient | None:
    """Initializes the LLMClient and loads the context file."""
    try:
        # LLMClient is designed to load API key from environment variables (via load_dotenv)
        # We pass None here because the client constructor will look it up.
        client = LLMClient(api_key) 
        
        context_path = Path(DEFAULT_CONTEXT_FILE)
        if not context_path.is_file():
            raise FileNotFoundError(f"Context file not found at: {context_path}. Please check the path.")

        print(f"✅ Initializing LLM Client...")
        print(f"✅ Loading context from: {context_path}...")
        
        # This sends the file content to the chat session once
        client.send_first_message_with_context(context_path) 
        
        print("\n--- Setup Complete ---")
        return client
    
    except AuthenticationError as e:
        print(f"❌ AUTHENTICATION ERROR: {e}")
        return None
    except Exception as e:
        print(f"❌ SETUP FAILED: {e}")
        return None


def display_menu():
    """Displays the interactive menu options."""
    print("\n" + "="*40)
    print("      LLM Context Processing Menu")
    print("="*40)
    print("1. Summarize Context (SUMMARIZER)")
    print("2. Ask Question about Context (QA)")
    print("3. Extract Entities (JSON-FORMATTER)")
    print("4. Clear Local Cache")
    print("5. Save chat history")
    print("6. Exit")
    print("-" * 40)


def main_interactive_loop(client: LLMClient):
    """The main interactive loop."""
    
    while True:
        display_menu()
        
        choice = input("Enter your choice (1-6): ").strip()
        
        try:
            if choice == '1':
                print("\n⚙️ Generating Summary...")
                print("\nThis would be a 5 sentence summary...")
                result = client.summarize()
                print("\n--- SUMMARIZATION RESULT ---")
                print(result)
                input(">> Please hit Enter to conntinue... ")
            
            elif choice == '2':
                question = input(">> Enter your question: ").strip()
                if not question:
                    print("Please enter a non-empty question.")
                    continue
                print("\n⚙️ Getting Answer...")
                result = client.ask(question)
                print("\n--- QA RESULT ---")
                print(result)
                input(">> Please hit Enter to conntinue... ")

            elif choice == '3':
                print("\n⚙️ Extracting Entities...")
                result = client.extract_entities()
                print("\n--- ENTITIES (JSON) ---")
                # Print the JSON output neatly
                print(json.dumps(result, indent=4)) 
                input(">> Please hit Enter to conntinue... ")

            elif choice == '4':
                client.clear_cache()
                input(">> Please hit Enter to conntinue... ")
                
            elif choice == '5':
                client.save_output()
                print("\n")
                input(">> Please hit Enter to conntinue... ")
            
            elif choice == '6':
                print("Exiting application. Goodbye!")
                break
            
            else:
                print("Invalid choice. Please enter a number between 1 and 5.")

        except Exception as e:
            # Catch any API or parsing errors that bubble up from the client methods
            print(f"\n🚨 AN ERROR OCCURRED during processing: {e}")
            print("Please try again or check logs for details.")


if __name__ == '__main__':
    # Initialize the client and load the context file
    llm_client = initialize_client_and_context()
    
    # Only run the loop if initialization was successful
    if llm_client:
        main_interactive_loop(llm_client)