import os
from dotenv import load_dotenv

# Load .env into environment variables
load_dotenv()

hf_token = os.getenv("HF_TOKEN")
print("HF Token:", hf_token[:10] + "...")