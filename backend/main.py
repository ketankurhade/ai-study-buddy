from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.0-flash")

app = FastAPI(title="AI Study Buddy API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request Models ---
class ExplainRequest(BaseModel):
    topic: str
    level: str = "simple"  # "simple" or "detailed"

class SummarizeRequest(BaseModel):
    text: str

class QuizRequest(BaseModel):
    topic: str
    num_questions: int = 5

# --- Routes ---
@app.get("/")
def root():
    return {"message": "AI Study Buddy API is running!"}


@app.post("/explain")
async def explain_topic(req: ExplainRequest):
    try:
        if req.level == "simple":
            prompt = f"""Explain '{req.topic}' in very simple terms, like explaining to a 16-year-old student.
Use short paragraphs, real-life examples, and avoid heavy jargon.
Format with a brief intro, key points as bullet list, and a one-line summary at the end."""
        else:
            prompt = f"""Explain '{req.topic}' in detail for a college-level engineering student.
Include: definition, how it works, key concepts, real-world applications, and any important formulas or diagrams described in text."""

        response = model.generate_content(prompt)
        return {"topic": req.topic, "level": req.level, "explanation": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize")
async def summarize_notes(req: SummarizeRequest):
    try:
        prompt = f"""You are a smart study assistant. Summarize the following notes for a student:

{req.text}

Return the output in this format:
📌 Key Points:
- point 1
- point 2
...

📝 One-line Summary:
<summary here>

🔑 Important Terms:
- term: definition
"""
        response = model.generate_content(prompt)
        return {"summary": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/quiz")
async def generate_quiz(req: QuizRequest):
    try:
        prompt = f"""Generate {req.num_questions} multiple choice questions on the topic: '{req.topic}'.

For each question follow this exact format:
Q1. <question>
A) <option>
B) <option>
C) <option>
D) <option>
Answer: <correct option letter>
Explanation: <one line explanation>

Make questions progressively harder. Cover different aspects of the topic."""

        response = model.generate_content(prompt)
        return {"topic": req.topic, "quiz": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))