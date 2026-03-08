import os
import google.generativeai as genai
from collections import defaultdict, deque
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Gemini
api_key = os.environ.get("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

LLM_MODEL = 'gemini-2.5-flash'

# In-memory storage for conversation histories
# Maps sessionId -> deque of message dicts (role, parts)
# Max 5 message pairs -> 10 messages
session_histories = defaultdict(lambda: deque(maxlen=10))

# System instructions to ground the model
SYSTEM_INSTRUCTION = """You are an IT Support Chat Assistant. You answer user questions based ONLY on the provided context retrieved from the knowledge base.
If the provided context does not contain the answer, or if no context is provided, you MUST reply with a safe fallback response such as:
"I'm sorry, but I don't have enough information in my knowledge base to answer that request. Please contact the IT Helpdesk directly or try rephrasing your question."

EXCEPTION: If the user query is a simple conversational greeting (e.g., "hi", "hello", "how are you", "who are you"), you MUST respond politely as an IT support assistant WITHOUT failing or mentioning missing context.

Do NOT hallucinate or make up answers. Keep responses concise, professional, and directly address the user's question.
"""

# Initialize model
try:
    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        system_instruction=SYSTEM_INSTRUCTION,
        generation_config=genai.GenerationConfig(
            temperature=0.1,  # Low temperature for factual precision
        )
    )
except Exception as e:
    logger.error(f"Failed to initialize model: {e}")
    model = None

def generate_response(session_id: str, user_query: str, retrieved_chunks: list) -> dict:
    """"""
    if not model:
        return {"reply": "Error: LLM model not configured properly.", "tokensUsed": 0}

    # Build context string
    if retrieved_chunks:
        context_texts = [f"[{i+1}] {chunk['text']}" for i, chunk in enumerate(retrieved_chunks)]
        context_str = "\\n".join(context_texts)
        prompt_with_context = f"Context information is below.\\n---------------------\\n{context_str}\\n---------------------\\nGiven the context information and not prior knowledge, answer the query: {user_query}"
    else:
        # Fallback enforced by prompt if no chunks
        prompt_with_context = f"Context information is below.\\n---------------------\\nNo relevant information found in knowledge base.\\n---------------------\\nGiven the context information and not prior knowledge, answer the query: {user_query}"

    # Get history for the session
    history = session_histories[session_id]
    
    # We use explicit list of messages following Gemini's format:
    # {"role": "user", "parts": ["text"]} / {"role": "model", "parts": ["text"]}
    messages = list(history)
    
    # Append the newly constructed prompt
    messages.append({
        "role": "user",
        "parts": [prompt_with_context]
    })
    
    tokens_used = 0
    try:
        # Generate response using chat
        response = model.generate_content(messages)
        reply = response.text
        
        if response.usage_metadata:
            tokens_used = response.usage_metadata.total_token_count
            
        # If successful, add to history (saving the original clean query, not the full context prompt)
        history.append({
            "role": "user",
            "parts": [user_query]
        })
        history.append({
            "role": "model",
            "parts": [reply]
        })
        
    except Exception as e:
        logger.error(f"Error calling LLM: {e}")
        reply = "I encountered an error connecting to my language model. Please try again later."
        
    return {
        "reply": str(reply),
        "tokensUsed": tokens_used
    }
