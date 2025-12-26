import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
EMBEDDING_MODEL = os.environ['EMBEDDING_MODEL']
CHAT_MODEL = os.environ['CHAT_MODEL']
