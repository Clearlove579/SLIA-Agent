import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver


def create_memory(db_path: str = "agent_memory.db") -> SqliteSaver:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)
