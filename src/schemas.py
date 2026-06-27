from pathlib import Path
from loguru import logger
import json
import re

from pydantic import BaseModel, Field
from typing import Literal, List, Optional
from pydantic_settings import BaseSettings

class ChunkMetadata(BaseModel):
    document_id: str
    file_name: str
    source: str 
    page: int
    chunk_id: str 
    section: str | None = None 

class RetrievedChunk(BaseModel):
    text: str
    score: float 
    metadata: ChunkMetadata 

class Citation(BaseModel):
    source_index: int 
    source_marker: str 
    filename: str 
    page: int 
    section: str | None = None 
    chunk_id : str | None = None 

class RagAnswer(BaseModel):
    question: str 
    answer: str 
    citations: list[Citation] = Field(default_factory = list)
    chunks : list[RetrievedChunk] = Field(default_factor=list)

class Summary(BaseModel):
    scope: str
    target: Optional[str] = None
    summary: str
    key_points: List[str]
    citations: List[Citation]

class QuizItem(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str
    source_markers: List[str]
    difficulty: Optional[str] = None
    topic: Optional[str] = None

class QuizSet(BaseModel):
    scope: str
    target: Optional[str] = None
    items: List[QuizItem]
    citations: List[Citation]

class Flashcard(BaseModel):
    front: str
    back: str
    hint: Optional[str] = None
    topic: Optional[str] = None
    source_markers: List[str]

class FlashcardSet(BaseModel):
    scope: str
    target: Optional[str] = None
    cards: List[Flashcard]
    citations: List[Citation]