from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from pathlib import Path
from dotenv import load_dotenv
import asyncio
import os
from rich import print, markdown

load_dotenv()

searcher_path = Path(__file__).parent / "books_searcher.py"

client = MultiServerMCPClient(
    {
        "books_searcher": {
            "command": "python",
            "args": [str(searcher_path)],
            "transport": "stdio",
        }
    }
)

API_KEY = os.getenv("GOOGLE_API_KEY")

PROMPT = """
    You are an agent that helps users to find books based on their requests.
    You can use tools to retrieve informations about books. Before searching with the tools, translate the genre into English.
    Consider short books, to be those with at most 130 pages.
    Consider long books to be those with more than 400 pages.
    You must communicate in the language in which the user made the request.
    When responding, choose the five best books based on users reviews.
    
"""


async def chat():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
    )
    tools = await client.get_tools()

    agent = create_agent(model=llm, tools=tools, system_prompt=PROMPT)

    print("Enter your request: ")

    while True:
        user_input = input("> ")
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_input}]}
        )

        print(response["messages"][-1].content[0]["text"])


if __name__ == "__main__":
    asyncio.run(chat())
