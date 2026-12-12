"""Campus Mart assistant: one RAG tool + one MCP tool + a grounded agent.

Run from this folder:  python agent.py
"""
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain.mcp import MCPAdapter
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

# ---- Models: use the same ones as your course project --------------------
# Ollama (local):  ollama pull qwen3.5:4b   and   ollama pull nomic-embed-text
# Gemini (cloud):  CHAT_PROVIDER = "google_genai", set the GOOGLE_API_KEY variable
CHAT_MODEL = os.getenv("CHAT_MODEL")
CHAT_PROVIDER = os.getenv("CHAT_PROVIDER")
EMBED_MODEL = os.getenv("EMBED_MODEL")
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER")

# ---- Step 2: RAG over the store policy -----------------------------------
text = (HERE / "data" / "store_policy.txt").read_text(encoding="utf-8")

# TODO 1: split `text` into chunks of 300 characters with 50 characters of overlap.
#   Hint: RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=...).split_text(text)
chunks = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n","\n"," ",""]
).split_text(text)

embeddings = init_embeddings(model=EMBED_MODEL, provider=EMBED_PROVIDER)

# TODO 2: embed the chunks and keep them in an in-memory vector store.
#   Hint: InMemoryVectorStore.from_texts(chunks, embeddings)
store = InMemoryVectorStore.from_texts(chunks,embeddings)

@tool
def search_policy(query: str) -> str:
    """Search the Campus Mart store policy: opening hours, returns, refunds,
    home delivery and fees, payment methods, loyalty points, damaged products."""
    # TODO 3: get the 3 most similar chunks and return their text joined by "\n---\n".
    #   Hint: docs = store.similarity_search(query, k=3)
    #         return "\n---\n".join(doc.page_content for doc in docs)
    docs = store.similarity_search(query, k=3)
    return "\n---\n".join(doc.page_content for doc in docs)


# ---- Step 4: the agent -----------------------------------------------------
SYSTEM_PROMPT = """You are the customer assistant of Campus Mart supermarket.
- Store rules (hours, returns, refunds, delivery, payment, loyalty, damaged items): call search_policy, and only rely on facts from search_policy or these store policies:
  * Opening hours: Every day from 9:00 AM to 11:00 PM (including Sundays); 2:00 PM opening on Eid days.
  * Returns: Unopened items within 7 days of purchase with original receipt; opened food items, frozen items, and personal-care products cannot be returned.
  * Refunds: Cash at the counter for cash payments; card, JazzCash, and Easypaisa refunded to the same account within 5 working days.
  * Home delivery: Free for orders of Rs. 3,000 or more; Rs. 150 delivery fee for orders below Rs. 3,000; delivered within 10 km from 10:00 AM to 9:00 PM.
  * Payment methods: Cash, debit and credit cards, JazzCash, and Easypaisa accepted; cheques are not accepted.
  * Loyalty card: 1 point per Rs. 100 spent; 100 points redeem for a Rs. 100 discount; points expire after 12 months.
  * Damaged or expired products: Bring back within 48 hours with the receipt for a free replacement.
- Product stock availability or item price: call check_stock.
- A question with two parts: use a tool for each part.
- Use only facts returned by the tools. Copy numbers and prices exactly.
- Keep answers to 1-2 short sentences.
- If the tools cannot answer the question, reply with this exact text and nothing else:
  I don't know. Please ask at the customer counter."""

QUESTIONS = [
    "Can I return an opened packet of biscuits?",
    "Is rice in stock, and what is its price?",
    "My order is Rs. 2,500. Is home delivery free?",
    "Is milk available, and can I pay with JazzCash?",
    "Who is the owner of Campus Mart?",
]


async def ask(agent, question: str) -> None:
    result = await agent.ainvoke({"messages": [HumanMessage(question)]})
    tools_used = [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    print(f"\nQ: {question}")
    print(f"Tools used: {tools_used or 'none'}")
    print(f"A: {result['messages'][-1].text}")


async def main() -> None:
    # TODO 6: start the MCP server, load its tools, and give the agent BOTH tools.
      async with MCPAdapter(HERE / "stock_server.py") as mcp:
          mcp_tools = await mcp.list_tools()
          agent = create_agent(
            model=init_chat_model(CHAT_MODEL, model_provider=CHAT_PROVIDER),
            tools=[ search_policy, *mcp_tools ],            # <- the RAG tool and the MCP tools
            system_prompt=SYSTEM_PROMPT,
          )
          for question in QUESTIONS:
              await ask(agent, question)

if __name__ == "__main__":
    asyncio.run(main())
