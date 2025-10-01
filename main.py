import os
import pathlib
import json
import fitz  # PyMuPDF
import google.generativeai as genai
from pydantic import BaseModel, ValidationError

# --- Pydantic Schema Definition ---
# This schema defines the structure of the JSON we want to extract.
# It ensures the data returned by the model is in the correct format.
class Review(BaseModel):
    """Pydantic model for a video game review."""
    game: str
    genre: str
    good: bool

# --- Configuration ---
# It's best practice to use environment variables for API keys.
# Set your GOOGLE_API_KEY in your system's environment variables.
try:
    GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']
    genai.configure(api_key=GOOGLE_API_KEY)
except KeyError:
    print("🚨 GOOGLE_API_KEY environment variable not set.")
    print("Please set your API key to run the script.")
    exit()

INPUTS_DIR = pathlib.Path("./inputs")

# --- Core Functions ---

def extract_text_from_pdf(pdf_path: pathlib.Path) -> str | None:
    """Extracts all text from a given PDF file."""
    try:
        with fitz.open(pdf_path) as doc:
            print(f"📄 Reading text from: {pdf_path.name}")
            text = "".join(page.get_text() for page in doc)
        return text
    except Exception as e:
        print(f"❌ Error reading {pdf_path.name}: {e}")
        return None

def extract_review_json(text: str, model) -> dict | None:
    """Sends text to Gemini and asks for a structured JSON output."""
    prompt = f"""
    Analyze the following video game review text.
    Based *only* on the text provided, extract the game's title, its genre,
    and whether the review is positive (good: true) or negative (good: false).

    Return the result as a JSON object. Do not include any other text or markdown.

    Review Text:
    ---
    {text}
    ---
    """
    try:
        print("🤖 Sending request to Gemini...")
        response = model.generate_content(prompt)
        # Clean up potential markdown code fences
        cleaned_response = response.text.strip().replace("```json", "").replace("```", "").strip()
        print("✅ Received response.")
        return json.loads(cleaned_response)
    except Exception as e:
        print(f"❌ Error calling Gemini API or parsing JSON: {e}")
        print(f"   Raw response received: {response.text}")
        return None

def print_reviews_as_markdown(reviews: list[Review]):
    """Prints a list of Review objects in a Markdown table format."""
    print("\n\n--- Video Game Reviews ---")
    if not reviews:
        print("No reviews were processed successfully.")
        return

    # Print table header
    print("| Game | Genre | Is it Good? |")
    print("|------|-------|-------------|")

    # Print table rows
    for review in reviews:
        good_emoji = "✅" if review.good else "❌"
        print(f"| {review.game} | {review.genre} | {good_emoji} |")
    print("\n")


# --- Main Execution ---

def main():
    """Main function to orchestrate the PDF processing and review extraction."""
    print("🚀 Starting PDF review extraction process...")

    # Ensure the 'inputs' directory exists
    if not INPUTS_DIR.is_dir():
        print(f"Directory '{INPUTS_DIR}' not found.")
        print("Please create it and add your PDF review files inside.")
        return

    # Configure the generative model to output JSON based on our Pydantic schema
    generation_config = genai.GenerationConfig(
        response_mime_type="application/json",
        response_schema=Review.model_json_schema()
    )
    model = genai.GenerativeModel(
        'gemini-2.5-flash-preview-05-20',
        generation_config=generation_config
    )

    reviews_list = []
    pdf_files = list(INPUTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in the '{INPUTS_DIR}' directory.")
        return

    for pdf_path in pdf_files:
        review_text = extract_text_from_pdf(pdf_path)
        if not review_text:
            continue

        json_data = extract_review_json(review_text, model)
        if not json_data:
            continue

        try:
            # Validate the JSON data against the Pydantic schema
            review_obj = Review(**json_data)
            reviews_list.append(review_obj)
            print(f"👍 Successfully parsed review for: {review_obj.game}")
        except ValidationError as e:
            print(f"❌ Pydantic validation error for {pdf_path.name}: {e}")
        
        print("-" * 20)


    print_reviews_as_markdown(reviews_list)

if __name__ == "__main__":
    main()
