import asyncio
import argparse
from google.adk.agents.llm_agent import Agent
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.models.google_llm import Gemini
from google.genai import errors as genai_errors
from dotenv import load_dotenv
from google.genai import types
# from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.adk.sessions import DatabaseSessionService
from google.adk.tools import load_memory
from google.adk.tools import FunctionTool
from custom_session import PostgresSessionService
from custom_memory import ChromaMemoryService
# from google.adk.memory import VertexAiMemoryBankService
from google.adk.models.lite_llm import LiteLlm
import os
load_dotenv()

OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# using ollama as API quota is over
ollama_llm = LiteLlm(
    model=f"ollama_chat/{OLLAMA_MODEL}",
    api_base=OLLAMA_API_BASE,
)

GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")

# <--------------------------------------->
# DB_URL = "sqlite:///./adk_sessions.db"
DB_URL=os.getenv("DATABASE_URL")

# <--------------------------------------->
# Using built-in inmemory service - not persistent
# memory_service=InMemoryMemoryService()

# Using our own chroma memory service - persistent
memory_service=ChromaMemoryService()

# <--------------------------------------->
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

async def retrieve_memory(query: str) -> str:
    """
    Search the agent's long-term memory and knowledge base for information 
    relevant to the query. 
    
    only call this tool at the start of a conversation when you want to check for 
    past user preferences or specific technical details.

    Args:
        query: The search string based on the user's query
    
    Returns:
        A structured string containing relevant facts or past conversation snippets.
    """
    app_name = "session_agent"
    user_id = "arpan"
    print(f"-> Agent is thinking... searching memory for '{query}'\n")
    
    results = await memory_service.search_memory(query=query,app_name=app_name,user_id=user_id)
    
    if not results:
        return "No information found in previous conversations"
    

    # 2. Structure the data for the Agent
    formatted_results = "\n".join([f"- {r}" for r in results])
    formatted_response = f"""The following is your CORE MEMORY. It contains facts you KNOW.
<CORE_MEMORY>
{formatted_results}
</CORE_MEMORY>
"""
    return formatted_response


# def auto_save_session_to_memory_callback(callback_context):
#     memory_service.add_session_to_memory(callback_context.session)

root_agent = Agent(
    # model=Gemini(model_name="gemini-2.5-flash-lite",retry_options=retry_config),
    model=ollama_llm,
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction=(
        "You are an intelligent assistant with long-term memory. "
        "1. ALWAYS call `retrieve_memory` at the start. "
        "2. The output of `retrieve_memory` is your CORE MEMORY. It contains facts you KNOW. "
        """3. If your memory contains the user's information and it is relevant to the query, use it naturally.
         NEVER say 'I don't have prior knowledge' if you have memory."""
        "4. Dont include core memory in your response."
        "5. DO NOT output the code 'retrieve_memory()' or mention the tool name in your final response. Just answer the user."
    ),
    tools=[FunctionTool(retrieve_memory)],
    # tools=[load_memory]
    # after_agent_callback=auto_save_session_to_memory_callback,
)

runner=Runner(
    agent=root_agent,
    app_name="session_agent",
    session_service=session_service,
    memory_service=memory_service
)

async def interactive_chat(session_id:str):
    print("Welcome to the interactive chat!\n")
    user_id="arpan"
    session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    if not session:
        session=await session_service.create_session(app_name="session_agent",user_id=user_id,session_id=session_id)

    while True:
        user_input=input("\nUser > ")
        print("\n")
        if user_input.strip().lower() in ["exit","quit","bye"]:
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
                    print(f"\rAI > {event.content.parts[0].text} \n")
        except genai_errors.APIError as err:
            print(''
                "\r Gemini API error: "
                f"{err.code} {err.status or ''} - {err.message or 'Unknown error'}"
            )
        except RuntimeError as err:
            print(f"\r Agent runtime error: {err}")
        except Exception as err:
            print(f"\r Unexpected agent failure: {err}")

    session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    await memory_service.add_session_to_memory(session,app_name="session_agent",user_id=user_id)


async def test_inmemory():
    user_id="arpan"

    # creating first session
    session_id="session_1" # in this session, we tell it our name
    session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    if not session:
        session=await session_service.create_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    
    # running in first session 
    try:
        print(" User > hi,my name is arpan,remember it ?")
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=types.Content(role="user",parts=[types.Part(text="hi,my name is shinchan?")])):
            if event.is_final_response() and event.content and event.content.parts:
                print(f"\rAI > {event.content.parts[0].text} \n") 
    except Exception as err:
        print(f"\r Unexpected agent failure: {err}")
    
    print("   ...Saving memory...\n")
    session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    await memory_service.add_session_to_memory(session,app_name="session_agent",user_id=user_id)
    await asyncio.sleep(5)

    # creating second session
    session_id="session_2" # in this session, we ask it our name without telling it. 
    session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    if not session:
        session=await session_service.create_session(app_name="session_agent",user_id=user_id,session_id=session_id)
    
    # running in second session 
    try:
        print(" User > do you remember my name ?")
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=types.Content(role="user",parts=[types.Part(text="do you remember my name ?")])):
            if event.is_final_response() and event.content and event.content.parts:
                print(f"\rAI > {event.content.parts[0].text} \n") 
    except Exception as err:
        print(f"\r Unexpected agent failure: {err}") 
    finally:
        session=await session_service.get_session(app_name="session_agent",user_id=user_id,session_id=session_id)
        await memory_service.add_session_to_memory(session,app_name="session_agent",user_id=user_id)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Run the AI Agent with specific session context.")
    parser.add_argument(
        "--session_id", 
        type=str, 
        default="first_session",
        help="The unique ID for this conversation thread."
    )
    args = parser.parse_args()
    # asyncio.run(test_inmemory())
    asyncio.run(interactive_chat(session_id=args.session_id))