# HCCDA-AI Lab 2: Campus Mart Assistant

- **Name:** Shuaib Fakhar
- **Roll Number:** 1234
- **Class:** hccda-ai

## Project Overview

Campus Mart AI assistant built with LangChain, RAG (`search_policy` over `data/store_policy.txt`), and a FastMCP tool (`check_stock` in `stock_server.py`).

## How to Run

1. Set environment variables in `.env` (see `.env.example`; never commit `.env` or API keys).
2. Run the agent from inside `supermarket_agent/`:
   ```bash
   uv run agent.py
   ```
