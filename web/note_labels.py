"""Local, note-specific labels, independent of paper metadata and session state."""

import sqlite3
import unicodedata
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def normalized_topic(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("研究主题必须为文字。")
    text = " ".join(unicodedata.normalize("NFKC", value).split())
    if len(text) > 60 or any(unicodedata.category(c) == "Cc" for c in text):
        raise ValueError("研究主题最多 60 字，不能包含控制字符。")
    return text


Topic = Annotated[str, BeforeValidator(normalized_topic)]
Color = Literal["green", "yellow", "blue", "pink", "purple"]
COLOR_NAMES = {"green": "绿色", "yellow": "黄色", "blue": "蓝色", "pink": "粉色", "purple": "紫色"}


class Labels(BaseModel):
    topic: Topic = ""
    color: Color = "green"


class TopicChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: Topic
    # A cross-page selection records the topic seen when each item was checked.
    previous: dict[Annotated[str, Field(min_length=1)], Topic] = Field(min_length=1)


def write_labels(db: sqlite3.Connection, note_id: str, topic: str, color: str) -> None:
    db.execute(
        """INSERT INTO note_labels(note_id,topic,color) VALUES (?,?,?)
           ON CONFLICT(note_id) DO UPDATE SET topic=excluded.topic, color=excluded.color""",
        (note_id, topic, color),
    )


def topics(db: sqlite3.Connection) -> list[dict[str, str | int]]:
    rows = db.execute(
        """SELECT coalesce(l.topic,'') AS name, count(*) AS total
           FROM paper_notes n LEFT JOIN note_labels l ON l.note_id=n.id
           GROUP BY name ORDER BY total DESC, name"""
    )
    return [{"name": row["name"], "count": row["total"]} for row in rows]


def assign_topic(db: sqlite3.Connection, change: TopicChange) -> None:
    db.execute("BEGIN IMMEDIATE")
    for note_id, previous in change.previous.items():
        current = db.execute(
            """SELECT coalesce(l.topic,''), coalesce(l.color,'green')
               FROM paper_notes n LEFT JOIN note_labels l ON l.note_id=n.id WHERE n.id=?""",
            (note_id,),
        ).fetchone()
        if current is None or current[0] != previous:
            raise HTTPException(409, "所选笔记或研究主题已变化，请刷新后重新选择。")
        write_labels(db, note_id, change.topic, current[1])
