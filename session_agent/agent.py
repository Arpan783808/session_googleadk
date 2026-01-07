import asyncio
from google.adk.agents.llm_agent import Agent
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.models.google_llm import Gemini
from google.genai import errors as genai_errors
from dotenv import load_dotenv
from google.genai import types
from google.adk.sessions import DatabaseSessionService
from custom_session import PostgresSessionService
from google.adk.models.lite_llm import LiteLlm
import os
load_dotenv()

OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# using ollama as API quota is over
ollama_llm = LiteLlm(
    model=f"ollama_chat/{OLLAMA_MODEL}",
    api_base=OLLAMA_API_BASE,
)

GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")

# DB_URL = "sqlite:///./adk_sessions.db"
DB_URL=os.getenv("DATABASE_URL")

memory_service=InMemoryMemoryService()

# Different session_services

# session_service=InMemorySessionService()

session_service=DatabaseSessionService(db_url=DB_URL)

# Using Custom Session Service 
# session_service=PostgresSessionService(db_url=os.getenv("DATABASE_URL"))


retry_config=types.HttpRetryOptions(
    attempts=3,
    exp_base=2,
    initial_delay=1,
    http_status_codes=[429,500,503,504]
)

root_agent = Agent(
    # model=Gemini(model_name="gemini-2.5-flash-lite",retry_options=retry_config),
    model=ollama_llm,
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction='Answer user questions to the best of your knowledge. Keep them simple and concise',
)

runner=Runner(
    agent=root_agent,
    app_name="session_agent",
    session_service=session_service,
    memory_service=memory_service
)

async def interactive_chat():
    print("Welcome to the interactive chat!")
    session_id="first_session"
    user_id="arpan"
    session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    if not session:
        session=await session_service.create_session(app_name="session_agent",user_id=user_id,session_id=session_id)

    while True:
        user_input=input("\nUser > ")
        if user_input.lower() in ["exit","quit","bye"]:
            print("👋exiting")
            break
        query_content=types.Content(role="user", parts=[types.Part(text=user_input)])
        try:
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session.id,
                new_message=query_content
            ):
                if event.is_final_response() and event.content and event.content.parts:
                    print(f"\rAI > {event.content.parts[0].text} ")
        except genai_errors.APIError as err:
            print(
                "\r Gemini API error: "
                f"{err.code} {err.status or ''} - {err.message or 'Unknown error'}"
            )
        except RuntimeError as err:
            print(f"\r Agent runtime error: {err}")
        except Exception as err:
            print(f"\r Unexpected agent failure: {err}")
        finally:
            await memory_service.add_session_to_memory(session)


if __name__=="__main__":
    asyncio.run(interactive_chat())