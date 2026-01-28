import uuid

from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain_postgres import PostgresChatMessageHistory
import psycopg

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from fastapi import FastAPI
from typing import Dict


# Load environment variables
load_dotenv()

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")



DB_USER = "postgres"
DB_PASSWORD = "Aamir%400786"  # @ is URL-encoded as %40
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "chat_db"  # or your database name if different

import os

# Construct connection string
CONN_STR = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)
from dotenv import load_dotenv
load_dotenv()
# llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
# Establish a synchronous connection to the database
# (or use psycopg.AsyncConnection for async)
sync_connection = psycopg.connect(CONN_STR)

# Create the table schema (only needs to be done once)
table_name = "chat_history"
PostgresChatMessageHistory.create_tables(sync_connection, table_name)

# Session ID will be managed per request

app = FastAPI()

# Store active chat histories
active_chats: Dict[str, PostgresChatMessageHistory] = {}

def get_chat_history(session_id: str) -> PostgresChatMessageHistory:
    """Get or create chat history for a session"""
    if session_id not in active_chats:
        active_chats[session_id] = PostgresChatMessageHistory(
            table_name,
            session_id,
            sync_connection=sync_connection
        )
    return active_chats[session_id]

from pydantic import BaseModel

class ChatRequest(BaseModel):
    user_query: str

@app.post("/chat")
async def chat(chat_request: ChatRequest, session_id: str):
    """Handle chat messages with session support"""
    try:
        # Get or create chat history for this session
        chat_history = get_chat_history(session_id)
        
        # Add user message to history
        chat_history.add_message(HumanMessage(content=chat_request.user_query))
        
        # Get AI response
        response = await llm.ainvoke(chat_history.messages)
        
        # Add AI response to history
        chat_history.add_message(AIMessage(content=response.content))
        
        return response.content
        
    except Exception as e:
        return f"Error processing your request: {str(e)}"

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
