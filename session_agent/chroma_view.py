# This file is for viewing the data being stored in chromab for testing purposes.
import chromadb
import pandas as pd
client = chromadb.HttpClient(host="localhost", port=8000)

collections = client.list_collections()
print(f"Found {len(collections)} collections: {[c.name for c in collections]}")

if collections:
    collection_name = "agent_brain" 
    collection = client.get_collection(collection_name)
    
    data = collection.get()
    
    print(f"\nContents of '{collection_name}' ({len(data['ids'])} items):")
    
    df = pd.DataFrame({
        "ID": data['ids'],
        "Type": [m.get('type', 'N/A') for m in data['metadatas']],
        "Source/Session": [m.get('source') or m.get('session_id') for m in data['metadatas']],
        "Content Preview": [doc for doc in data['documents']],
        "user_id": [m.get('user_id') for m in data['metadatas']],
        "app_name": [m.get('app_name') for m in data['metadatas']],
    })
    print(df)
else:
    print("No collections found. Did you run the agent yet?")