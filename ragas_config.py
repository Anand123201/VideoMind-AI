
import os
from dotenv import load_dotenv
from google import genai

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings

# Load API key from .env
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

# Initialize Gemini client
client = genai.Client(api_key=GOOGLE_API_KEY)

# Configure Gemini as the RAGAS evaluation LLM
evaluator_llm = llm_factory(
    "gemini-3.5-flash-lite",
    provider="google",
    client=client
)

# Configure Gemini embeddings
evaluator_embeddings = GoogleEmbeddings(
    client=client,
    model="gemini-embedding-001"
)

print("RAGAS Gemini configuration initialized successfully!")
