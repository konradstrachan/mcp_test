# src/main.py
# --------------------------------------------------------------
# OpenAI‑compatible MCP server – now supports:
#   • get_date_time()      → current UTC date & time
#   • get_day_of_week()   → current weekday name
# --------------------------------------------------------------

import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

# ------------------------------------------------------------------
# 1️⃣  FastAPI application
# ------------------------------------------------------------------
app = FastAPI(title="OpenAI-Compatible MCP Server")

# ------------------------------------------------------------------
# 2️⃣  CORS – allow pre‑flight requests (needed by OpenWebUI)
# ------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production restrict this list
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# 3️⃣  Data models (minimal OpenAI style)
# ------------------------------------------------------------------
class FunctionCall(BaseModel):
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)

class ChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    function_call: Optional[FunctionCall] = None

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]

class ChatCompletionResponse(BaseModel):
    id: str
    object: str
    created: int
    choices: List[Dict[str, Any]]
    usage: Optional[Dict[str, int]] = None

# ------------------------------------------------------------------
# 4️⃣  Core helper functions
# ------------------------------------------------------------------
def get_date_time() -> str:
    """Return the current UTC date and time in ISO-8601 format."""
    return datetime.datetime.utcnow().isoformat() + "Z"

def get_day_of_week() -> str:
    """Return the weekday name for today (e.g. 'Monday')."""
    return datetime.datetime.utcnow().strftime("%A")

# ------------------------------------------------------------------
# 5️⃣  Very naive intent detection
# ------------------------------------------------------------------
TIME_KEYWORDS = {"time", "date", "now", "current", "what is the time", "what is the date"}
DAY_KEYWORDS = {"day", "weekday", "what day is it", "what day", "what day is today"}

def contains_any(text: str, keywords: set[str]) -> bool:
    """Return True if any keyword is a substring of the lower‑cased text."""
    text_lc = text.lower()
    return any(k in text_lc for k in keywords)

# ------------------------------------------------------------------
# 6️⃣  Endpoint – /v1/chat/completions
# ------------------------------------------------------------------
@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(req: ChatCompletionRequest):
    """
    Handles:
    * Explicit function calls: get_date_time / get_day_of_week
    * Implicit time or day queries
    * Non‑time queries → friendly “I can only answer time/day questions”
    """
    # 1️⃣  Grab the last user message
    last_user_msg: Optional[ChatMessage] = None
    for msg in reversed(req.messages):
        if msg.role == "user":
            last_user_msg = msg
            break

    if not last_user_msg:
        raise HTTPException(status_code=400, detail="No user message found.")

    # 2️⃣  If an explicit function call was made
    if last_user_msg.function_call:
        fc = last_user_msg.function_call
        if fc.name == "get_date_time":
            result = get_date_time()
            function_response = {
                "role": "assistant",
                "content": None,
                "function_call": {"name": "get_date_time", "arguments": {"result": result}},
            }
        elif fc.name == "get_day_of_week":
            result = get_day_of_week()
            function_response = {
                "role": "assistant",
                "content": None,
                "function_call": {"name": "get_day_of_week", "arguments": {"result": result}},
            }
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported function call: only `get_date_time` and `get_day_of_week` are available."
            )

    # 3️⃣  No explicit call – implicit detection
    elif last_user_msg.content and contains_any(last_user_msg.content, TIME_KEYWORDS):
        # Time‑related question
        result = get_date_time()
        function_response = {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "get_date_time", "arguments": {"result": result}},
        }

    elif last_user_msg.content and contains_any(last_user_msg.content, DAY_KEYWORDS):
        # Day‑related question
        result = get_day_of_week()
        function_response = {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "get_day_of_week", "arguments": {"result": result}},
        }

    # 4️⃣  Default fallback
    else:
        function_response = {
            "role": "assistant",
            "content": "I can only answer time‑or‑day questions. Please ask about the current time or weekday.",
            "function_call": None,
        }

    # 5️⃣  Assemble the OpenAI‑style response
    response = ChatCompletionResponse(
        id="chatcmpl-001",
        object="chat.completion",
        created=int(datetime.datetime.utcnow().timestamp()),
        choices=[
            {
                "index": 0,
                "message": function_response,
                "finish_reason": "function_call" if last_user_msg.function_call else "stop",
            }
        ],
        usage={
            "prompt_tokens": len(str(req.messages)),
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    )
    return response
