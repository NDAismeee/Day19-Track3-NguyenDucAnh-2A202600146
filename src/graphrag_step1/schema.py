from __future__ import annotations

from pydantic import BaseModel, Field


class Triple(BaseModel):
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)


class TripleExtraction(BaseModel):
    triples: list[Triple]

