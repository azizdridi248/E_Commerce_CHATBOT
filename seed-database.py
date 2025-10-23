import os
import asyncio
from datetime import datetime
from motor.motor_asyncio import AsyncIOMotorClient
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores.mongodb_atlas import MongoDBAtlasVectorSearch
from langchain.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from models.itemSchema import ItemList

load_dotenv()

# ---------------- Config ----------------
MONGO_URI = os.getenv("MONGO_URI")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ---------------- MongoDB Async Client ----------------
client = AsyncIOMotorClient(MONGO_URI)
db = client["inventory_database"]
collection = db["items"]

# ---------------- LLM Setup ----------------
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7,
    api_key=GOOGLE_API_KEY
)

parser = PydanticOutputParser(pydantic_object=ItemList)

# ---------------- Helper Functions ----------------
async def setup_collection():
    """Ensure 'items' collection exists."""
    collections = await db.list_collection_names()
    if "items" not in collections:
        await db.create_collection("items")
        print("✅ Created 'items' collection")
    else:
        print("✅ 'items' collection already exists")

async def create_vector_search_index():
    """Create vector search index for embeddings."""
    try:
        await collection.drop_indexes()
        vector_search_idx = {
            "name": "vector_index",
            "type": "vectorSearch",
            "definition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": 768,
                        "similarity": "cosine"
                    }
                ]
            }
        }
        await db.command({
            "createSearchIndexes": "items",
            "indexes": [vector_search_idx]
        })
        print("🧠 Vector search index created")
    except Exception as e:
        print("⚠️ Could not create vector index:", e)

async def create_item_summary(item: dict) -> str:
    manufacturer = f"Made in {item['manufacturer_address']['country']}"
    categories = ", ".join(item["categories"])
    user_reviews = " ".join(
        [f"Rated {r['rating']} on {r['review_date']}: {r['comment']}" for r in item["user_reviews"]]
    )
    basic_info = f"{item['item_name']} {item['item_description']} from the brand {item['brand']}"
    price_info = f"At full price it costs: {item['prices']['full_price']} USD, On sale it costs: {item['prices']['sale_price']} USD"
    notes = item.get("notes", "")
    return f"{basic_info}. Manufacturer: {manufacturer}. Categories: {categories}. Reviews: {user_reviews}. Price: {price_info}. Notes: {notes}"

async def generate_synthetic_data():
    """Generate synthetic furniture items using LLM."""
    prompt = f"""
    Generate 10 furniture items with these fields: 
    item_id, item_name, item_description, brand, manufacturer_address, prices, categories, user_reviews, notes.
    {parser.getFormatInstructions()}
    """
    print("🤖 Generating synthetic data using LLM...")
    response = await llm.invoke(prompt=prompt, max_tokens=1500)
    return await parser.aparse_async(response.text)

# ---------------- Main Seeding Function ----------------
async def seed_database():
    try:
        # Test MongoDB connection
        await db.command({"ping": 1})
        print("✅ Connected to MongoDB Atlas")

        # Setup collection & vector index
        await setup_collection()
        await create_vector_search_index()

        # Clear existing data
        await collection.delete_many({})
        print("🧹 Cleared existing data from 'items' collection")

        # Generate synthetic data
        synthetic_data = await generate_synthetic_data()

        # Prepare documents with summaries
        records_with_summaries = []
        for item in synthetic_data:
            summary = await create_item_summary(item)
            records_with_summaries.append({
                "page_content": summary,
                "metadata": item
            })

        # Setup embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            api_key=GOOGLE_API_KEY,
            model="text-embedding-004"
        )

        # Store embeddings in MongoDB Atlas vector search
        await MongoDBAtlasVectorSearch.from_documents(
            documents=records_with_summaries,
            embedding=embeddings,
            collection=collection,
            index_name="vector_index",
            text_key="embedding_text",
            embedding_key="embedding"
        )
        print("✅ Successfully processed & saved all records!")

    except Exception as e:
        print("❌ Error seeding database:", e)

    finally:
        client.close()

# ---------------- Run ----------------
if __name__ == "__main__":
    asyncio.run(seed_database())
