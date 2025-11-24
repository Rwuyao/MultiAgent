from typing import Annotated
from langchain_experimental.tools import PythonREPLTool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool


# Tavily 搜索工具，用于搜索
tavily_tool = TavilySearchResults(
    tavily_api_key="tvly-dev-xx",  # 也可以直接传入（不推荐硬编码）
    max_results=3,  # 最多返回3条结果（默认5条）
    search_depth="basic",  # 搜索深度：basic（快速）/advanced（深度，耗额度）
)

# Python REPL 工具，用于执行 Python 代码
repl = PythonREPLTool()
@tool
def python_repl(
    code: Annotated[str, "The python code to execute to generate your chart."],
):
    """Use this to execute python code. If you want to see the output of a value,
    you should print it out with `print(...)`. This is visible to the user."""
    try:
        result = repl.run(code)
    except BaseException as e:
        return f"Failed to execute. Error: {repr(e)}"


    return f"Successfully executed:\n```python\n{code}\n```\n"
