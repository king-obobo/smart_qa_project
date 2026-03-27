import click
from pathlib import Path
import json
from smart_qa.client import LLMClient 
from dotenv import load_dotenv
import os


load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

def save_output(path: Path, content: str | dict):
    """Saves the given content (string or dictionary) to the specified file path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Handle dictionary (JSON) output
    if isinstance(content, dict):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(content, f, indent=4)
    # Handle string output
    else:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)

# --- Common Click Options ---

common_options = [
    click.option(
        '--file', 
        'file_path', 
        type=click.Path(exists=True, path_type=Path),
        required=True, # Context file is mandatory for all core commands
        help='Path to a text file to load as the required session context.'
    ),
    click.option(
        '--save', 
        'save_path', 
        type=click.Path(path_type=Path),
        help='Path to save the command output (summary, QA answer, or JSON entities).'
    ),
    click.option(
        '--clear-cache', 
        'clear_cache', 
        is_flag=True, 
        default=False, 
        help='Force clear the local conversation history (cache) before running the command.'
    )
]

def add_common_options(func):
    for option in reversed(common_options):
        func = option(func)
    return func

# --- Main CLI Group ---

@click.group()
def cli():
    """
    A command-line tool for summarizing, extracting entities, or 
    answering questions based on a provided text context file.
    """
    pass

# --- Command Logic ---

def process_command(client: LLMClient, file_path: Path, clear_cache: bool, command_func, save_path: Path = None):
    """Generic function to handle setup, context loading, execution, and saving."""
    
    # 1. Handle --clear-cache flag
    if clear_cache:
        client.clear_cache()
        
    # 2. Load the context into the chat session
    click.echo(f"Loading context from: {file_path}...")
    client.send_first_message_with_context(file_path)
    
    # 3. Execute the command function (summary, ask, or extract)
    output = command_func()
    
    # 4. Display the output
    if isinstance(output, dict):
        click.echo("\n--- ENTITIES EXTRACTED (JSON) ---")
        click.echo(json.dumps(output, indent=4))
    else:
        click.echo("\n--- OUTPUT ---")
        click.echo(output)

    # 5. Handle --save flag
    if save_path:
        save_output(save_path, output)
        click.echo(f"\nSuccessfully saved output to {save_path}")


@cli.command()
@add_common_options
def summarize(file_path: Path, save_path: Path, clear_cache: bool):
    """
    Summarizes the context loaded from the file using the SUMMARIZER persona.
    """
    try:
        client = LLMClient(api_key=api_key)
        
        # Use lambda to wrap client.summarize() for process_command
        process_command(
            client=client,
            file_path=file_path,
            clear_cache=clear_cache,
            command_func=lambda: client.summarize(),
            save_path=save_path
        )

    except Exception as e:
        click.echo(click.style(f"An error occurred: {e}", fg='red'))


@cli.command(name="ask")
@click.option(
    '-q', '--question', 
    'question', 
    required=True, 
    help='The question to ask the model based on the loaded context.'
)
@add_common_options
def ask_context(file_path: Path, save_path: Path, clear_cache: bool, question: str):
    """
    Answers a question based ONLY on the context file using the QA persona.
    """
    try:
        client = LLMClient(api_key=api_key)
        
        # Use lambda to wrap client.ask(question) for process_command
        process_command(
            client=client,
            file_path=file_path,
            clear_cache=clear_cache,
            command_func=lambda: client.ask(question),
            save_path=save_path
        )

    except Exception as e:
        click.echo(click.style(f"An error occurred: {e}", fg='red'))


@cli.command(name="extract-entities")
@add_common_options
def extract_entities_command(file_path: Path, save_path: Path, clear_cache: bool):
    """
    Extracts People, Dates, and Locations into a JSON object using the JSON-FORMATTER persona.
    """
    try:
        client = LLMClient(api_key=api_key)
        
        # Use lambda to wrap client.extract_entities() for process_command
        process_command(
            client=client,
            file_path=file_path,
            clear_cache=clear_cache,
            command_func=lambda: client.extract_entities(),
            save_path=save_path
        )

    except Exception as e:
        click.echo(click.style(f"An error occurred: {e}", fg='red'))


if __name__ == '__main__':
    cli()