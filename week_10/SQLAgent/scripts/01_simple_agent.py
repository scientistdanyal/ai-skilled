# scripts/01_simple_agent.py
import os, sys
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase

# Optional providers
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google")  # google, openai, ollama
MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")  # cheap model name if you have quota

def abs_path(*parts):
    return os.path.abspath(os.path.join(*parts))

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = abs_path(HERE, "..", "sql_agent_class.db")
DB_URI = f"sqlite:///{DB_PATH}"

def build_agent(db):
    """Try to build an LLM SQL agent, return None if keys or quota are missing."""
    try:
        if LLM_PROVIDER == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI
            from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
            from langchain_community.agent_toolkits.sql.base import create_sql_agent
            llm = ChatGoogleGenerativeAI(
                model=MODEL, temperature=0,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                max_output_tokens=1000,
            )

        toolkit = SQLDatabaseToolkit(db=db, llm=llm)
        return create_sql_agent(llm=llm, toolkit=toolkit, verbose=True)
    except Exception as e:
        print(f"[info] Agent disabled, reason: {e}")
        return None

def main():
    load_dotenv()
    db = SQLDatabase.from_uri(DB_URI)
    print(f"DB connected at {DB_PATH}")

    agent = build_agent(db)
    mode = "agent" if agent is not None else "sql"
    if mode == "agent":
        print("LLM agent is ON. Ask in natural language. Type exit to quit.")
    else:
        print("SQL only mode is ON, no tokens used. Enter SQL statements directly. Type exit to quit.")
        print("Examples: SELECT name FROM sqlite_master WHERE type='table';")
        print("          SELECT * FROM orders LIMIT 5;")

    while True:
        q = input("\nYour input: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue

        try:
            if mode == "agent":
                try:
                    result = agent.invoke({"input": q})
                    print(result.get("output", result))
                except Exception as e:
                    print(f"[info] Agent failed, switching to SQL only mode. Reason: {e}")
                    agent = None
                    mode = "sql"
            else:
                # direct SQL execution, returns a string table
                out = db.run(q)
                print(out)
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
