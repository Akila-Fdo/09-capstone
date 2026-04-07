import asyncio
import aiohttp
import os

from dotenv import load_dotenv
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import ConfigurableField
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr


load_dotenv()
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
os.environ.setdefault("LANGCHAIN_PROJECT", "langchain-course-capstone-project")


# Constants and Configuration
MODEL_NAME = "meta-llama/llama-3.1-8b-instruct"
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
SERPAPI_API_KEY = SecretStr(os.environ["SERPAPI_API_KEY"])

# LLM and Prompt Setup
llm = ChatOpenAI(
    model=MODEL_NAME,
    temperature=0.0,
    streaming=True,
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
).configurable_fields(
    callbacks=ConfigurableField(
        id="callbacks",
        name="callbacks",
        description="A list of callbacks to use for streaming",
    )
)

prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You're a helpful assistant. You have access to tools to help answer questions. "
        "ALWAYS use a tool to generate your response. If a question requires search or math, "
        "use the appropriate tool (serpapi, add, multiply, etc). For chat, greetings, or direct "
        "responses, use the 'respond' tool. After getting results from any tool (except respond), "
        "use the final_answer tool to provide your complete response."
    )),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# we use the article object for parsing serpapi results later
class Article(BaseModel):
    title: str
    source: str
    link: str
    snippet: str

    @classmethod
    def from_serpapi_result(cls, result: dict) -> "Article":
        return cls(
            title=result["title"],
            source=result["source"],
            link=result["link"],
            snippet=result["snippet"],
        )

# Tools definition
# note: we define all tools as async to simplify later code, but only the serpapi
# tool is actually async
@tool
async def add(x: float, y: float) -> float:
    """Add 'x' and 'y'."""
    return x + y

@tool
async def multiply(x: float, y: float) -> float:
    """Multiply 'x' and 'y'."""
    return x * y

@tool
async def exponentiate(x: float, y: float) -> float:
    """Raise 'x' to the power of 'y'."""
    return x ** y

@tool
async def subtract(x: float, y: float) -> float:
    """Subtract 'x' from 'y'."""
    return y - x

@tool
async def respond(text: str) -> str:
    """Use this tool to respond directly to the user without calling other tools."""
    return text

@tool
async def serpapi(query: str) -> list[Article]:
    """Use this tool to search the web."""
    params = {
        "api_key": SERPAPI_API_KEY.get_secret_value(),
        "engine": "google",
        "q": query,
    }
    async with aiohttp.ClientSession() as session:
        async with session.get(
            "https://serpapi.com/search",
            params=params
        ) as response:
            results = await response.json()
    return [Article.from_serpapi_result(result) for result in results["organic_results"]]

@tool
async def final_answer(answer: str, tools_used: list[str]) -> dict[str, str | list[str]]:
    """Use this tool to provide a final answer to the user."""
    return {"answer": answer, "tools_used": tools_used}

tools = [add, subtract, multiply, exponentiate, respond, final_answer, serpapi]
# note when we have sync tools we use tool.func, when async we use tool.coroutine
name2tool = {tool.name: tool.coroutine for tool in tools}

# Streaming Handler
class QueueCallbackHandler(AsyncCallbackHandler):
    def __init__(self, queue: asyncio.Queue):
        self.queue = queue
        self.final_answer_seen = False

    async def __aiter__(self):
        while True:
            if self.queue.empty():
                await asyncio.sleep(0.1)
                continue
            token_or_done = await self.queue.get()
            if token_or_done == "<<DONE>>":
                return
            if token_or_done:
                yield token_or_done
    
    async def on_llm_new_token(self, *args, **kwargs) -> None:
        chunk = kwargs.get("chunk")
        if chunk and chunk.message.additional_kwargs.get("tool_calls"):
            if chunk.message.additional_kwargs["tool_calls"][0]["function"]["name"] == "final_answer":
                self.final_answer_seen = True
        self.queue.put_nowait(kwargs.get("chunk"))
    
    async def on_llm_end(self, *args, **kwargs) -> None:
        if self.final_answer_seen:
            self.queue.put_nowait("<<DONE>>")
        else:
            self.queue.put_nowait("<<STEP_END>>")

async def execute_tool(tool_call: AIMessage) -> ToolMessage:
    tool_name = tool_call.tool_calls[0]["name"]
    tool_args = tool_call.tool_calls[0]["args"]
    tool_out = await name2tool[tool_name](**tool_args)
    return ToolMessage(
        content=f"{tool_out}",
        tool_call_id=tool_call.tool_calls[0]["id"]
    )


def get_final_answer_call(tool_calls: list[AIMessage]) -> tuple[str | None, dict | None]:
    for tool_call in tool_calls:
        tool_call_data = tool_call.tool_calls[0]
        if tool_call_data["name"] == "final_answer":
            return tool_call_data["args"]["answer"], tool_call_data
        elif tool_call_data["name"] == "respond":
            # respond tool is used for direct replies
            answer = tool_call_data["args"]["text"]
            return answer, {"args": {"answer": answer, "tools_used": ["respond"]}}
    return None, None

# Agent Executor
class CustomAgentExecutor:
    def __init__(self, max_iterations: int = 3):
        self.chat_history: list[BaseMessage] = []
        self.max_iterations = max_iterations
        self.agent = (
            {
                "input": lambda x: x["input"],
                "chat_history": lambda x: x["chat_history"],
                "agent_scratchpad": lambda x: x.get("agent_scratchpad", [])
            }
            | prompt
            | llm.bind_tools(tools, tool_choice="required")
        )

    async def _stream_tool_calls(
        self,
        query: str,
        streamer: QueueCallbackHandler,
        agent_scratchpad: list[AIMessage | ToolMessage],
    ) -> tuple[list[AIMessage], str]:
        response = self.agent.with_config(callbacks=[streamer])
        outputs: list[AIMessage] = []
        plain_text_chunks: list[str] = []

        async for token in response.astream(
            {
                "input": query,
                "chat_history": self.chat_history,
                "agent_scratchpad": agent_scratchpad,
            }
        ):
            tool_calls = token.additional_kwargs.get("tool_calls")
            if not tool_calls:
                if token.content:
                    plain_text_chunks.append(str(token.content))
                continue

            if tool_calls[0]["id"]:
                outputs.append(token)
            elif outputs:
                outputs[-1] += token

        return [
            AIMessage(
                content=message.content,
                tool_calls=message.tool_calls,
                tool_call_id=message.tool_calls[0]["id"],
            )
            for message in outputs
        ], "".join(plain_text_chunks).strip()

    async def invoke(self, input: str, streamer: QueueCallbackHandler) -> dict[str, str | list[str]]:
        # invoke the agent but we do this iteratively in a loop until
        # reaching a final answer
        count = 0
        final_answer: str | None = None
        final_answer_call: dict | None = None
        agent_scratchpad: list[AIMessage | ToolMessage] = []

        while count < self.max_iterations:
            # invoke a step for the agent to generate a tool call
            tool_calls, fallback_text = await self._stream_tool_calls(
                query=input,
                streamer=streamer,
                agent_scratchpad=agent_scratchpad,
            )

            # If no tool calls were made (shouldn't happen with tool_choice="required"),
            # and we have fallback text, continue to next iteration to give model another chance
            if not tool_calls:
                count += 1
                if count >= self.max_iterations:
                    # Last resort: if we hit max iterations with no tools, use fallback text
                    if fallback_text:
                        final_answer = fallback_text
                        final_answer_call = {
                            "args": {
                                "answer": final_answer,
                                "tools_used": [],
                            }
                        }
                    break
                continue

            # gather tool execution coroutines
            tool_obs = await asyncio.gather(
                *[execute_tool(tool_call) for tool_call in tool_calls]
            )
            # append tool calls and tool observations to the scratchpad in order
            for tool_call, tool_output in zip(tool_calls, tool_obs):
                agent_scratchpad.extend([
                    tool_call,
                    tool_output,
                ])

            count += 1
            # if the tool call is the final answer tool, we stop
            final_answer, final_answer_call = get_final_answer_call(tool_calls)
            
            # Only break the loop if we found a final answer
            if final_answer is not None:
                break
            
        # add the final output to the chat history, we only add the "answer" field
        self.chat_history.extend([
            HumanMessage(content=input),
            AIMessage(content=final_answer if final_answer else "No answer found")
        ])

        # Ensure streaming terminates even when no explicit final_answer tool call was emitted.
        if not streamer.final_answer_seen:
            streamer.queue.put_nowait("<<DONE>>")

        if final_answer_call and "args" in final_answer_call:
            return {
                "answer": final_answer_call["args"].get("answer", "No answer found"),
                "tools_used": final_answer_call["args"].get("tools_used", []),
            }

        return {"answer": "No answer found", "tools_used": []}

# Initialize agent executor
agent_executor = CustomAgentExecutor()  