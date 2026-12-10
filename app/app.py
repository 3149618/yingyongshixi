# -*- coding: utf-8 -*-
"""
Streamlit 交互界面：AI小说辅助创作系统主入口。
界面采用"浅色底 + 白色卡片 + 墨绿主色"的设计语言，分三个标签页组织功能。
运行方式：在项目根目录执行  streamlit run app/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# 把项目根目录加入模块搜索路径，保证 streamlit run 从任意目录启动都能导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline import NovelPipeline

# ================= 页面与全局样式 =================
st.set_page_config(page_title="AI小说辅助创作系统", page_icon="📖", layout="wide")

# 自定义 CSS：收窄留白、圆角按钮、侧边栏配色、状态胶囊（shadcn 风格）
st.markdown("""
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.4rem; }
    div.stButton > button {
        width: 100%; border-radius: 10px; font-weight: 500;
        border: 1px solid rgba(23,23,23,.14); transition: all .12s ease;
    }
    div.stButton > button:hover {
        border-color: #02743B; color: #02743B;
        box-shadow: 0 2px 10px rgba(2,116,59,.14);
    }
    section[data-testid="stSidebar"] { background: #FBFBFC; }
    .pill {
        display: inline-block; padding: 2px 12px; margin-right: 8px;
        border-radius: 999px; font-size: 12px;
        background: #E5FFF2; color: #004D26; border: 1px solid rgba(2,116,59,.25);
    }
    .pill-gray { background: #F1F1F3; color: #52525B; border-color: rgba(23,23,23,.12); }
</style>
""", unsafe_allow_html=True)

# session_state 在页面刷新之间保存小说数据（Streamlit 每次交互会重跑整个脚本）
if "pipeline" not in st.session_state:
    st.session_state.pipeline = NovelPipeline()


def chapter_table():
    """把所有章节的评审结果整理成表格数据（只展示小模型评分与客观统计）。"""
    rows = [{
        "章节": f"第{c['no']}章",
        "综合分": c["eval"]["score"],
        "重复率": c["eval"]["repetition"],
        "字数": c["eval"]["length"],
        "已重写": "是" if c["rewritten"] else "否",
    } for c in sorted(st.session_state.pipeline.chapters, key=lambda c: c["no"])]
    return pd.DataFrame(rows)


# ================= 侧边栏：创作设置 =================
with st.sidebar:
    st.header("⚙️ 创作设置")
    topic = st.text_input("题材", "东方玄幻")
    style = st.text_input("文风", "热血、爽快")
    characters = st.text_area("主要人物设定", "林尘：落魄少年，觉醒神秘古塔，逆天崛起", height=90)
    inspiration = st.text_area("本章情节要求（启发式输入，可留空）", "", height=70)
    temperature = st.slider("创意程度 temperature", 0.1, 1.5, config.DEFAULT_TEMPERATURE, 0.1)
    st.divider()
    st.caption("**小模型联动规则**")
    st.info(f"章节评分 < `{config.SCORE_THRESHOLD}` 时，自动携带小模型的修改意见重写 `{config.MAX_REWRITE}` 次", icon="🔄")

# ================= 顶部标题 =================
_, title_col = st.columns([0.08, 0.92])
with title_col:
    st.title("AI 小说辅助创作系统")
    st.markdown(
        '<span class="pill">大模型 · DeepSeek 生成</span>'
        '<span class="pill">小模型 · TF-IDF 分类器评审</span>'
        '<span class="pill pill-gray">评分联动 · 自动重写</span>',
        unsafe_allow_html=True,
    )

# ================= 三个功能标签页 =================
tab_create, tab_review, tab_works = st.tabs(["✍️ 创作台", "🔍 小模型评审", "📚 作品与日志"])

# ---------- 标签页1：创作台 ----------
with tab_create:
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("1. 生成大纲")
        if st.button("🪄 生成全书大纲", use_container_width=True):
            with st.spinner("大模型正在构思大纲..."):
                st.session_state.pipeline.create_outline(topic, style, characters, temperature)
            st.rerun()
        if st.session_state.pipeline.outline:
            with st.container(border=True):
                st.markdown(st.session_state.pipeline.outline)
        else:
            st.caption("尚无大纲：填写左侧设定后点击上方按钮生成。")

    with right:
        st.subheader("2. 续写章节")
        chapter_no = st.number_input("章节号", 1, 8, len(st.session_state.pipeline.chapters) + 1)
        chapter_plan = st.text_input("本章剧情要点", "主角初入宗门，遭遇刁难")
        if st.button("📝 生成本章（含小模型评审）", use_container_width=True,
                     disabled=not st.session_state.pipeline.outline):
            with st.status("大模型生成中，随后小模型评审...", expanded=False) as status:
                text, result, rewritten = st.session_state.pipeline.write_chapter(
                    int(chapter_no), chapter_plan, inspiration, temperature)
                status.update(label=f"第{chapter_no}章完成，评分 {result['score']}"
                                    + ("（已自动重写）" if rewritten else ""),
                              state="complete", expanded=False)
            st.rerun()
        if st.session_state.pipeline.chapters:
            latest = max(st.session_state.pipeline.chapters, key=lambda c: c["no"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("最新章节综合分", latest["eval"]["score"],
                      delta="已重写" if latest["rewritten"] else None)
            m2.metric("重复率", f"{latest['eval']['repetition']:.2f}")
            m3.metric("字数", latest["eval"]["length"])
            m4.metric("评审轮次", 2 if latest["rewritten"] else 1)
            with st.container(border=True):
                st.markdown(latest["text"])

# ---------- 标签页2：小模型评审 ----------
with tab_review:
    st.subheader("章节评审明细")
    if st.session_state.pipeline.chapters:
        st.dataframe(
            chapter_table(),
            use_container_width=True,
            hide_index=True,
            column_config={
                "综合分": st.column_config.ProgressColumn("综合分", min_value=0.0, max_value=1.0, format="%.3f"),
                "重复率": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.subheader("章节质量评分走势")
        curve = pd.DataFrame([(c["no"], c["eval"]["score"]) for c in sorted(st.session_state.pipeline.chapters, key=lambda c: c["no"])],
                             columns=["章节", "综合分"]).set_index("章节")
        st.line_chart(curve, height=300)
        st.caption("横轴为章节号，纵轴为小模型给出的综合质量评分（0~1），反映逐章质量变化。")
    else:
        st.info("还没有任何章节通过评审。先在「创作台」生成大纲和章节。", icon="🔍")

# ---------- 标签页3：作品与日志 ----------
with tab_works:
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("导出作品")
        if st.session_state.pipeline.chapters and st.button("📦 导出完整小说", use_container_width=True):
            path = st.session_state.pipeline.export_novel()
            st.success(f"已导出：{path}", icon="✅")
            st.download_button("⬇️ 下载全文 TXT", data=path.read_text(encoding="utf-8"),
                               file_name=path.name, use_container_width=True)
        elif not st.session_state.pipeline.chapters:
            st.caption("生成章节后即可导出。")

    with right:
        st.subheader("联动日志")
        if st.session_state.pipeline.history:
            st.code("\n".join(st.session_state.pipeline.history[-14:]), language=None)
            st.caption("记录大小模型联动的完整过程，录屏时可重点展示。")
        else:
            st.caption("暂无操作记录。")
