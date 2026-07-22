import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from typing import List
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
load_dotenv()



class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="Thr agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )

llm = ChatAnthropic(model="claude-sonnet-4-6")
web_search_tool = TavilySearch()

tools = [web_search_tool]

agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)

if __name__ == "__main__":
    response = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="new job openings for AI Engineer in New York this week"
                )
            ]
        }
    )
    
    print(response)
