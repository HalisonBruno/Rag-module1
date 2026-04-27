import os
from dotenv import load_dotenv

load_dotenv()

# --- OpenAI ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

# --- Supabase ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
VECTOR_TABLE = "documents"

# --- Chunking ---
CHUNK_SIZE = 512        # tokens per chunk
CHUNK_OVERLAP = 80      # overlap tokens (~15%)
CHUNK_MIN_LENGTH = 50   # discard chunks shorter than this

# --- Google Drive ---
GOOGLE_CREDENTIALS_FILE = os.getenv("GOOGLE_CREDENTIALS_FILE", "credentials.json")
GOOGLE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# --- Ingestion ---
PDF_INPUT_DIR = os.getenv("PDF_INPUT_DIR", "./docs/samples")
SUPPORTED_EXTENSIONS = [".pdf"]
