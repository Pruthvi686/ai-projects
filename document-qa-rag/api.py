"""Question-answering API. Start with: uvicorn api:app"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag import Assistant

state = {}


@asynccontextmanager
async def lifespan(app):
    state["assistant"] = Assistant()
    yield


app = FastAPI(title="Document Q&A", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/ask")
def ask(q: Question):
    return state["assistant"].answer(q.question)
