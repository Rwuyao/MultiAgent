import functools
import os
from io import BytesIO  # 内存文件对象
from PIL import Image as PILImage
from langchain_openai import ChatOpenAI
from AgentState import AgentState
from AgentNode import create_agent,agent_node
from Tools import tavily_tool,repl
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from Router import router
from langchain_core.messages import BaseMessage,HumanMessage
# 可视化图
from IPython.display import Image, display

#初始化 qianwen LLM 
research_llm = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key="sk-xx",
    openai_api_base="https://api.deepseek.com"
)

table_llm = ChatOpenAI(
    model="qwen3-max",
    openai_api_key="sk-xx",
    openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 研究智能体及其节点
research_agent = create_agent(
    research_llm,  # 使用 research_llm 作为研究智能体的语言模型
    [tavily_tool],  # 研究智能体使用 Tavily 搜索工具
    tool_message=(
        "Before using the search engine, carefully think through and clarify the query."
        " Then, conduct a single search that addresses all aspects of the query in one go",
    ),
    custom_notice=(
        "Notice:\n"
        "Only gather and organize information. Do not generate code or give final conclusions, leave that for other assistants."
    ),
)

# 使用 functools.partial 创建研究智能体的节点，指定该节点的名称为 "Researcher"
research_node = functools.partial(agent_node, agent=research_agent, name="Researcher")

table_agent = create_agent(
    table_llm,  # 使用 table_llm 作为图表生成器智能体的语言模型
    [repl],  # 图表生成器智能体使用 Python REPL 工具
    tool_message="Generate code using the provided data, with the goal of displaying the data in a tabular format through the Python REPL tool.",  # 系统消息，指导智能体如何生成图表
    custom_notice="Notice:\n"
    "If you have completed all tasks, respond with FINAL ANSWER.",
)

# 使用 functools.partial 创建图表生成器智能体的节点，指定该节点的名称为 "Chart_Generator"
table_node = functools.partial(agent_node, agent=table_agent, name="Table_Generator")

# 定义工具列表，包括 Tavily 搜索工具和 Python REPL 工具
tools = [tavily_tool, repl]

# 创建工具节点，负责工具的调用
tool_node = ToolNode(tools)


# 创建一个状态图 workflow，使用 AgentState 来管理状态
workflow = StateGraph(AgentState)

# 将研究智能体节点、图表生成器智能体节点和工具节点添加到状态图中
workflow.add_node("Researcher", research_node)
workflow.add_node("Table_Generator", table_node)
workflow.add_node("call_tool", tool_node)

# 为 "Researcher" 智能体节点添加条件边，根据 router 函数的返回值进行分支
workflow.add_conditional_edges(
    "Researcher",
    router,  # 路由器函数决定下一步
    {
        "continue": "Table_Generator",  # 如果 router 返回 "continue"，则传递到 Table_Generator
        "call_tool": "call_tool",  # 如果 router 返回 "call_tool"，则调用工具
        "__end__": END  # 如果 router 返回 "__end__"，则结束工作流
    },
)

workflow.add_conditional_edges(
    "Table_Generator",
    router,  # 同样使用 router 函数决定下一步
    {
        "continue": "Researcher",  # 如果 router 返回 "continue"，则回到 Researcher
        "call_tool": "call_tool",  # 如果 router 返回 "call_tool"，则调用工具
        "__end__": END  # 如果 router 返回 "__end__"，则结束工作流
    },
)

# 为 "call_tool" 工具节点添加条件边，基于“sender”字段决定下一个节点
# 工具调用节点不更新 sender 字段，这意味着边将返回给调用工具的智能体
workflow.add_conditional_edges(
    "call_tool",
    lambda x: x["sender"],  # 根据 sender 字段判断调用工具的是哪个智能体
    {
        "Researcher": "Researcher",  # 如果 sender 是 Researcher，则返回给 Researcher
        "Table_Generator": "Table_Generator",  # 如果 sender 是 Table_Generator，则返回给 Table_Generator
    },
)

# 添加开始节点，将流程从 START 节点连接到 Researcher 节点
workflow.add_edge(START, "Researcher")

# 编译状态图以便后续使用
graph = workflow.compile()

# try:
#     # 生成图片二进制数据
#     img_bytes = graph.get_graph(xray=True).draw_mermaid_png()
#     # 包装成内存文件对象，用Pillow打开并显示
#     img = PILImage.open(BytesIO(img_bytes))  # 始终用 Pillow 处理图片
#     img.show()  # 调用系统默认图片查看器，临时文件自动删除
# except Exception as e:
#     print(f"错误原因：{e}")
#     print("排查：")
#     print("1. 确保Pillow已安装（pip install pillow）")
#     print("2. 若无法打开，可能是系统默认图片查看器不支持内存文件，可改用方案1或保存文件方案")


events = graph.stream(
    {
        "messages": [
            HumanMessage(
                content="Obtain the GDP growth rate of the china from 2000 to 2020, "
            "and then plot a Table with Python. End the task after generating the Table。"
            )
        ],
    },
    # 设置最大递归限制
    {"recursion_limit": 20},
    stream_mode="values"
)

for event in events:
    if "messages" in event:
        event["messages"][-1].pretty_print()  # 打印消息内容

print("End")