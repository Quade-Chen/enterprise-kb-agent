# 企业知识库智能问答 Agent

把 2 万字企业员工手册变成能问答、能拒答、能调工具的对话系统。

**解决的问题**：大模型不知道公司内部规定 —— 直接问它会编造（幻觉）；把 2 万字全塞进 prompt 又装不下、太贵、关键信息被淹没。这个项目用 RAG + Function Calling 解决。

---

## 演示

```
你：我叫欧包，现在在广州待业
AI：你好，欧包。……你自己的个人情况，比如求职、社保这类，我这边没有相关资料，查不到也不好乱讲。

你：我刚才说我叫什么
AI：你刚才说的是「欧包」——原话是「我叫欧包，在广州待业」。

你：年假有几天
🔧 调用了 search_handbook（keyword=年假）
AI：[按司龄 10/15/20 天的表格] + 首年折算 + 结转规则

你：公司食堂几点开饭
🔧 调用了 search_handbook（keyword=食堂）
AI：没查到。手册「餐饮与下午茶」一节只提到：餐补 25 元/日、加班餐 30 元、下午茶…建议咨询行政部门。
```

---

## 效果

自建 20 题测试集（15 题有答案 + 5 题故意问手册里没有的）：

| 组 | 题量 | 结果 |
|:--|:--|:--|
| A 组（有答案） | 15 | **15/15 答对** |
| B 组（无答案，考拒答） | 5 | **5/5 正确拒答** |

编造次数：**0**。

> B 组里最狠的一题是「公司食堂几点开饭」——手册第 613 行确有「工卡为门禁、考勤、**食堂**消费三合一卡」这句话，**有词无答案**。模型没有被这个词骗去编造营业时间，而是检索两次后如实说明没查到，并列出实际有的餐饮福利。

---

## 技术栈

- **Python 3.15.2**
- **DeepSeek API**（`deepseek-flash`，function calling）
- **硅基流动 bge-m3**（Embedding，1024 维）
- **Streamlit 1.68.0**（界面）
- `requests` / `python-dotenv`
- **未使用 LangChain / ChromaDB** —— 向量检索、余弦相似度、工具分发全部手写

---

## 架构

```
                      ┌─────────────────────────┐
用户提问 ─────────────▶│  app.py（Streamlit）     │
                      │  session_state: 对话状态  │
                      └───────────┬─────────────┘
                                  │ run_agent(question, on_tool, history)
                      ┌───────────▼─────────────┐
                      │  ① 首轮请求               │
                      │  messages + 3 个 tools 声明│
                      └───────────┬─────────────┘
                                  │
                       finish_reason == "tool_calls" ?
                          │                    │
                       是 │                    │ 否（stop）
              ┌───────────▼──────────┐         │
              │ ② 白名单分发 execute_tool │         │
              │   get_weather         │         │
              │   calculate           │         │
              │   search_handbook ────┼──┐      │
              └───────────┬──────────┘  │      │
                          │             │      │
              ┌───────────▼──────────┐  │      │
              │ ③ 结果回灌 role:tool   │  │      │
              └───────────┬──────────┘  │      │
                          │             │      │
                          └── 回到 ① ────┼──────┤
                       (max_rounds=5)   │      │
                                        │      │
                      ┌─────────────────▼──────▼──┐
                      │ search_handbook 内部：       │
                      │ 关键词 → bge-m3 → 1024 维   │
                      │ → 与 83 块向量算余弦 → top_2 │
                      │ → 拼接 context              │
                      └────────────────────────────┘
```

---

## 项目结构

```
enterprise-kb-agent/
├── app.py                 # Streamlit 界面（入口）
├── agent_tools.py         # ★ Agent 主体：3 个工具 + 工具声明 + run_agent 主循环
├── rag_tools.py           # ★ 检索基础：split_text / embed / cosine
├── build_index.py         # 给任意 txt/md 建向量索引
├── handbook.txt           # 语料：2 万字企业员工手册（虚构）
├── requirements.txt
└── .env                   # API Key（不入库，见 .gitignore）
```

> `index.json`（83 块 × 1024 维，1.9 MB）是构建产物，已在 `.gitignore` 中排除，运行 `python build_index.py` 生成。

---

## 运行

```bash
pip install -r requirements.txt

# 建索引（首次，约 2 分钟）
python build_index.py

# 启动界面
streamlit run app.py
```

`.env` 需要两项：

```
DEEPSEEK_API_KEY=sk-...
SILICONFLOW_API_KEY=sk-...
```

---

## 核心实现说明

### 1. RAG：切分 → 向量化 → 检索

| 环节 | 选择 | 为什么 |
|:--|:--|:--|
| 切分 | `size=300`、`overlap=50`（约 17%） | 300 字 ≈ 一个完整条款；重叠防止条款被切断后语义丢失 |
| 向量化 | bge-m3（1024 维） | 中文语义效果好，硅基流动有免费额度 |
| 检索 | **余弦相似度排序取 top_2** | 见下方「踩过的坑」第 1 条 |
| 拼装 | `"\n\n".join(hits)` 进 context | 明确告诉模型"只能依据这些回答" |

### 2. Function Calling：三段式

```python
# ① 声明工具（给模型看的说明书）
tools = [{"type": "function", "function": {"name": "search_handbook", ...}}]

# ② 请求 → 模型返回 tool_calls
# ③ 解析 arguments（JSON 字符串→字典）→ 白名单分发 → 结果回灌
messages.append({"role": "tool", "tool_call_id": tc["id"], "content": str(result)})
```

**为什么用手写白名单分发而不是 `eval` / `globals()`**：

```python
def execute_tool(name, args):
    if name == "get_weather":   return get_weather(args.get("city", ""))
    elif name == "calculate":   return calculate(args.get("expression", ""))
    elif name == "search_handbook": return search_handbook(args.get("keyword", ""))
    else:                       return f"未知工具：{name}"
```

模型返回的工具名是**不可信输入**。用 `globals()[name]` 分发，等于让模型能调用进程里任意函数。

### 3. 多轮记忆

模型的记忆不存在模型那边，**存在你手里的列表里**：

```python
messages = [{"role": "system", ...}]
messages.extend(history)                        # 之前的对话
messages.append({"role": "user", "content": q}) # 这一句
```

界面上的 `history` 存在 `st.session_state`（跨交互不丢，关浏览器就丢），长期记录才落盘 JSON。

---

## 踩过的坑

### ① 绝对相似度阈值不可行

**现象**：4 块玩具数据时 top1 相似度 0.82，切成 83 块真实文档后降到 0.69 / 0.76 / 0.60。

**原因**：中文短句余弦相似度有 0.35–0.48 的"底噪"——无关句子也不低。

**结论**：阈值（如 >0.7）会把所有问题都判成"不相关"。改成**排序取 top-k**，并用"最高分明显偏低则拒答"做兜底。

### ② 表格被切碎

**现象**：制度文档里的表格被定长切分切断，表头和数据分家。检索回来的是一块残缺表壳：`| 入职 3 年，年假多少天？ | 10 天 | 3.3.1 |`。

**这次侥幸靠"速查表密度高"凑齐了答案 —— 是运气，不是设计。**

**正确做法**：按标题 / 表格边界切分（`MarkdownHeaderTextSplitter` 之类），或对表格做单独预处理。

### ③ 模型会改写工具结果

**现象**：工具返回 `晴，26 度`，模型输出 `天气晴朗，气温 26 度，**很适合外出活动**`。

**风险**：工具说"余额 1000 元"，模型说"约莫还能用两个月" —— 真实的客诉来源。

**做法**：system 里加硬约束「严格依据工具返回的内容，不要添加工具没有提到的判断或建议」；关键字段仍要做二次校验。

### ④ 测试题本身可能是错的

我出的第 20 题「公司有多少名员工」，脚本判它幻觉（答 1,850 人）。核查后发现 —— **手册第 59、63 行明写「1,850 人」，它答对了**。是我只 grep 了"员工人数"，没想到文档写作"员工规模"。

**教训**：出拒答题必须**多关键词穷举确认全文无答案**，否则测的是自己的盲区。

### ⑤ ChromaDB 在 Python 3.15 装不上

原计划用 ChromaDB，`pip install chromadb` 实际失败（依赖链不兼容）。

**替代方案**：向量存 JSON（`[{"text":..., "vec":[...]}]`）。83 块 1.9 MB，加载毫秒级 —— **这个规模根本不需要向量数据库**。

> 数据量到万级以上、需要增量更新和高并发时，才考虑上 Chroma / Milvus / pgvector。
