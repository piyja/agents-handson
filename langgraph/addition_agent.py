import logging
import argparse
from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

logger = logging.getLogger(__name__)


def add(a: int, b: int) -> int:
    """Add two numbers and return their sum.

    Args:
        a: First number.
        b: Second number.
    """
    logger.debug("Tool invoked: add(a=%s, b=%s)", a, b)
    result = a + b
    logger.info("[tool called] add(%s, %s) = %s", a, b, result)
    return result


# use local models ran with llama-barn
llm = ChatOpenAI(model="gemma-4-26b-a4b-q4", base_url="http://localhost:2276/v1", api_key="ollama")
tools = [add]
llm_with_tools = llm.bind_tools(tools, parallel_tool_calls=False)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def assistant(state: AgentState):
    logger.debug("Assistant node invoked with %d message(s)", len(state["messages"]))
    sys_msg = SystemMessage(
        content="You are a helpful assistant. Use the add(a, b) tool whenever the user asks you to add numbers."
    )
    response = llm_with_tools.invoke([sys_msg] + state["messages"])
    logger.debug("LLM response type: %s", type(response).__name__)
    if hasattr(response, "tool_calls") and response.tool_calls:
        logger.info("LLM requested tool calls: %s", [tc["name"] for tc in response.tool_calls])
    return {"messages": [response]}


builder = StateGraph(AgentState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")
graph = builder.compile()


def _configure_logging(level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.setLevel(numeric)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Addition agent")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging verbosity (default: INFO)",
    )
    args = parser.parse_args()
    _configure_logging(args.log_level)

    logger.info("Addition Agent ready (log level: %s)", args.log_level)
    print("Type your request (e.g. 'please add 2+2'). Ctrl+C to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            logger.debug("User input: %s", user_input)
            result = graph.invoke({"messages": [HumanMessage(content=user_input)]})
            logger.debug("Graph returned %d message(s)", len(result["messages"]))
            for m in result["messages"]:
                m.pretty_print()
            print()
        except KeyboardInterrupt:
            logger.info("Shutting down.")
            break
