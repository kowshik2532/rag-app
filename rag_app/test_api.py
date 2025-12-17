from dotenv import load_dotenv
import os
from openai import OpenAI

# Load .env file
load_dotenv()

def check_api_key():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print("❌ No API key found. Make sure .env is in the same folder and contains OPENAI_API_KEY")
        return

    print("🔑 API Key loaded successfully!")
    try:
        client = OpenAI(api_key=key)
        # List available models (cheap test)
        models = client.models.list()
        print("✅ API key works! First model:", models.data[0].id)
    except Exception as e:
        print("❌ API key test failed:", e)

if __name__ == "__main__":
    check_api_key()
