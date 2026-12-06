import os
import sys
import json
import requests
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("DEEPSEEK_API_KEY")
URL = "https://api.deepseek.com/chat/completions"

# rag_tools.py 与本文件同目录；index.json 也在本目录（项目根）
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
sys.path.insert(0, HERE)
from rag_tools import embed, cosine


# ========== ⓪ 身份与边界（必须是 messages 的第一条）==========
SYSTEM = """你是一名企业知识库助手，服务于云杉科技的员工。
回答时严格依据工具返回的内容，不要添加工具没有提到的判断或建议。
凡是涉及公司制度、假期、报销、考勤、福利的问题，必须调用 search_handbook 查询，不要凭常识回答。
如果工具查不到，就如实告诉用户"没查到"，不要编造。"""


# ========== ① 工具本体：真会干活的函数 ==========
def get_weather(city):
    data = {"广州": "晴，26 度", "北京": "多云，18 度"}
    return data.get(city, "查不到这个城市")


def calculate(expression):
    # 白名单校验：只允许数字和四则运算符和括号，绝不让模型随便塞代码
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "只支持数字和 + - * / ( )"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"算不出来：{e}"


_index = None          # 模块级缓存，第一次读文件，之后不再读


def load_index():
    global _index
    if _index is None:
        path = os.path.join(ROOT, "index.json")
        f = open(path, "r", encoding="utf-8")
        _index = json.load(f)        # 是一个列表，83 个 {"text":..., "vec":[...]}
        f.close()
    return _index


def search_handbook(keyword, top_k=2):
    idx = load_index()
    q_vec = embed(keyword)

    scores = []
    for i in range(len(idx)):
        scores.append((cosine(q_vec, idx[i]["vec"]), i))
    scores.sort(reverse=True)

    hits = []
    for s, i in scores[:top_k]:
        hits.append(idx[i]["text"])
    return "\n\n".join(hits)


# ========== ② 工具声明：给模型看的说明书 ==========
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个城市今天的天气",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，例如 广州"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算一个数学表达式，支持 + - * / 和括号。用户要求精确算数时必须用它，不要自己心算",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "例如 12345*6789"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_handbook",
            "description": "在云杉科技员工手册里检索相关内容。凡是涉及公司制度、假期、报销、考勤、福利的问题，都必须用它查，不要凭常识回答",
            "parameters": {
                "type": "object",
                "properties": {"keyword": {"type": "string", "description": "检索关键词，例如 年假"}},
                "required": ["keyword"],
            },
        },
    },
]


# ========== ③ 分发：名字 → 函数（白名单，不用 eval / globals）==========
def execute_tool(name, args):
    if name == "get_weather":
        return get_weather(args.get("city", ""))
    elif name == "calculate":
        return calculate(args.get("expression", ""))
    elif name == "search_handbook":
        return search_handbook(args.get("keyword", ""))
    else:
        return f"未知工具：{name}"


# ========== ④ 主循环 ==========
def run_agent(question, max_rounds=5, on_tool=None, history=None):
    messages = [{"role": "system", "content": SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    for r in range(1, max_rounds + 1):
        resp = requests.post(
            URL,
            headers={"Authorization": "Bearer " + key},
            json={
                "model": "deepseek-flash",
                "max_tokens": 3000,
                "messages": messages,
                "tools": tools,
            },
            timeout=60,
        )

        if resp.status_code != 200:
            return f"请求失败 {resp.status_code}（{resp.text[:120]}）"

        data = resp.json()
        msg = data["choices"][0]["message"]
        messages.append(msg)

        # 没有工具要调了 → 它要说话了，结束
        if not msg.get("tool_calls"):
            return msg["content"]

        # 还有工具要调 → 一个个执行，结果回灌
        for tc in msg["tool_calls"]:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"])
            except Exception:
                args = {}

            try:
                result = execute_tool(name, args)          # ← 先算出来
            except Exception as e:
                result = f"工具执行失败：{e}"

            if on_tool:                                    # ← 再通知界面
                on_tool(name, args, str(result))
            else:
                print(f"    [第 {r} 轮] 调 {name}({args})")
                print(f"             → {str(result)[:60]}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": str(result),
            })

    return "（超过最大轮数，停止）"


# ========== ⑤ 测试 ==========
if __name__ == "__main__":
    questions = [
        "广州今天天气怎么样",
        "帮我算一下 12345 乘 6789",
        "上海今天天气怎么样",
        "你是谁",
        "广州天气怎么样，顺便帮我算 88*99",
        "年假有几天",
        "公司食堂几点开饭",
    ]
    for q in questions:
        print("=" * 55)
        print("问：", q)
        print("答：", run_agent(q))