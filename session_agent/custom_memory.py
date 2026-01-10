import time
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from google.adk.sessions import Session
from google.adk.memory.base_memory_service import BaseMemoryService

# Our custom memory service
class ChromaMemoryService(BaseMemoryService):
    # Our chroma service is running on localhost:8000. 
    # We have chosen chroma server mode for our application.
    def __init__(self, host="localhost", port=8000, collection_name="agent_brain"):
        """
        Connects to the local Chroma Server.
        """
        print(f"<> Connecting to Memory Server at {host}:{port}...")
        
        # 1. Connect to the Chroma Server
        self.client = chromadb.HttpClient(
            host=host,
            port=port,
            settings=Settings(allow_reset=True, anonymized_telemetry=False)
        )
        
        # 2. Setup Embeddings (The "Translator")
        # We use a free, local model (all-MiniLM-L6-v2)
        # It downloads once (~80MB) and runs on your CPU.
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef
        )
        print(f"<> Connected to collection: '{collection_name}'")

    async def add_session_to_memory(self, session: Session,app_name:str,user_id:str):
        """
        Parses a Session object and stores its conversation history into Vector Memory.
        """
        if not session.events:
            print(f"No events found in {session.id} session")
            return
        # We assume the session contains a sequence of events. 
        # We want to store meaningful text.
        
        transcript_parts = []
        for event in session.events:
            # We only care about events that have text content (User/Model)
            if hasattr(event, 'content') and event.content and event.content.parts:
                role = event.content.role  # 'user' or 'model'
                text = event.content.parts[0].text
                if text and text.strip():
                    transcript_parts.append(f"{role.upper()}: {text}")

        if not transcript_parts:
            return

        full_conversation_text = "\n".join(transcript_parts)

        # 2. Save to Chroma
        # We use the session.id as part of the unique ID to avoid duplication
        # if we save the same session multiple times (it will overwrite/update).
        unique_id = f"sess_mem_{session.id}"

        print(f"Adding Session {session.id} to Long-Term Memory...\n")
 
        self.collection.upsert( 
            documents=[full_conversation_text],
            metadatas=[{
                "type": "dynamic",
                "session_id": session.id,
                "app_name": app_name,
                "user_id": user_id,
                "timestamp": time.time()
            }],
            ids=[unique_id]
        )

    async def search_memory(self, query: str,app_name:str,user_id:str, limit: int = 10) -> list[str]:
        """
        The Search Function.
        Retrieves both Static Rules AND Past Chat Context.
        """ 
        if not query.strip():
            print("No query provided")
            return []
        results = self.collection.query(
            query_texts=[query],
            n_results=limit,
            where={
                "$and": [
                    {"app_name": app_name},
                    {"user_id": user_id}
                ]
            }
        )
        return results['documents'][0] if results['documents'] else []

    def wipe_memory(self):
        self.client.delete_collection(self.collection.name)
        print("🧹 Memory wiped clean.")
