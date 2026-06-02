from fastapi import FastAPI
from pydantic import BaseModel
import sqlite3
from datetime import datetime

conn = sqlite3.connect('access_log.db', check_same_thread=False)
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS access_log (
id INTEGER PRIMARY KEY AUTOINCREMENT,
name TEXT,
confidence REAL, 
decision TEXT,
timestamp TEXT
)
""")
conn.commit()

app = FastAPI()

class Item(BaseModel):
    name: str
    confidence: float
    decision: str

@app.get("/")
def root():
    return {"message": "logging api running"}

@app.post("/log")
def log(item: Item):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = item.name
    confidence = item.confidence
    decision = item.decision
    cur.execute("""
        INSERT INTO access_log (name, confidence, decision, timestamp)
        VALUES (?, ?, ?, ?)
        """, (name, confidence, decision, timestamp))
    conn.commit()

    return {"message": "logged successfully"}
