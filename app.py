import streamlit as st
from agent_tools import run_agent


st.title("云杉科技 · 企业知识库助手")
st.caption("2 万字员工手册 · 83 块索引 · 3 个工具（天气 / 计算器 / 手册检索）")

# ① 两个状态，都要初始化
if "messages" not in st.session_state:      # 界面上显示的气泡
    st.session_state.messages = []
if "history" not in st.session_state:       # 发给模型的对话历史
    st.session_state.history = []

# ② 重画历史
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

# ③ 输入框
q = st.chat_input("问点什么… 比如：年假有几天？")
if q:
    # 存 + 显示用户这句
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)

    # 调 Agent，同时显示它调了什么工具
    with st.chat_message("assistant"):
        trace = st.empty()                      # 一块留白，用来显示"正在调工具"

        def show_tool(name, args, result):
            args_str = ",".join(f"{k}={v}" for k, v in args.items())
            trace.caption(f"🔧 调用了 {name}({args_str})")

        with st.spinner("正在想…"):
            answer = run_agent(q, on_tool=show_tool, history=st.session_state.history)

        st.write(answer)

    # 存回答 + 把这一轮加进 history（下一句才有记忆）
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.history.append({"role": "user", "content": q})
    st.session_state.history.append({"role": "assistant", "content": answer})