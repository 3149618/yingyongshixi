# -*- coding: utf-8 -*-
"""
Streamlit 交互界面：AI小说辅助创作系统主入口。
运行方式：在项目根目录执行  streamlit run app/app.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # 无显示环境下也能画图
import matplotlib.pyplot as plt
import streamlit as st

# 把项目根目录加入模块搜索路径，保证 streamlit run 从任意目录启动都能导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline import NovelPipeline

# 页面基础设置
st.set_page_config(page_title="AI小说辅助创作系统", layout="wide")
st.title("AI 小说辅助创作系统")
st.caption("大模型（DeepSeek）负责生成，小模型（本地TF-IDF分类器）负责评审与联动调优")

# session_state 用来在页面刷新之间保存小说数据（Streamlit 每次交互会重跑整个脚本）
if "pipeline" not in st.session_state:
    st.session_state.pipeline = NovelPipeline()

# ================= 侧边栏：创作设置 =================
with st.sidebar:
    st.header("创作设置")
    topic = st.text_input("题材", "东方玄幻")
    style = st.text_input("文风", "热血、爽快")
    characters = st.text_area("主要人物设定", "林尘：落魄少年，觉醒神秘古塔，逆天崛起")
    inspiration = st.text_area("本章情节要求（启发式输入，可留空）", "")
    temperature = st.slider("创意程度 temperature", 0.1, 1.5, config.DEFAULT_TEMPERATURE, 0.1)
    st.divider()
    st.markdown(
        f"评分阈值：`{config.SCORE_THRESHOLD}`\n\n"
        f"未达标章节会自动携带小模型反馈重写 `{config.MAX_REWRITE}` 次"
    )

# ================= 左栏：大纲与章节生成 =================
left, right = st.columns(2)

with left:
    st.subheader("1. 生成大纲")
    if st.button("生成全书大纲", use_container_width=True):
        with st.spinner("大模型正在构思大纲..."):
            st.session_state.pipeline.create_outline(topic, style, characters, temperature)
        st.rerun()
    if st.session_state.pipeline.outline:
        st.markdown(st.session_state.pipeline.outline)

    st.subheader("2. 续写章节")
    chapter_no = st.number_input("章节号", 1, 8, len(st.session_state.pipeline.chapters) + 1)
    chapter_plan = st.text_input("本章剧情要点", "主角初入宗门，遭遇刁难")
    if st.button("生成本章（含小模型评审）", use_container_width=True) and st.session_state.pipeline.outline:
        with st.spinner("大模型生成中，随后小模型评审..."):
            text, result, rewritten = st.session_state.pipeline.write_chapter(
                int(chapter_no), chapter_plan, inspiration, temperature)
        st.rerun()

    # 展示最新生成的一章
    if st.session_state.pipeline.chapters:
        latest = max(st.session_state.pipeline.chapters, key=lambda c: c["no"])
        st.markdown(f"**第{latest['no']}章{'（已自动重写）' if latest['rewritten'] else ''}**")
        st.text_area("章节正文", latest["text"], height=320, key="latest_chapter")

with right:
    st.subheader("3. 小模型评审结果")
    # 表格展示每一章的评分明细
    if st.session_state.pipeline.chapters:
        rows = [{
            "章节": f"第{c['no']}章",
            "情感": c["eval"]["sentiment"],
            "综合分": c["eval"]["score"],
            "正面概率": c["eval"]["confidence"],
            "重复率": c["eval"]["repetition"],
            "字数": c["eval"]["length"],
        } for c in sorted(st.session_state.pipeline.chapters, key=lambda c: c["no"])]
        st.dataframe(rows, use_container_width=True)

        # 全书情感曲线图：横轴章节号，纵轴小模型给出的正面概率
        st.subheader("全书情感曲线")
        curve = st.session_state.pipeline.sentiment_curve()
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot([n for n, _ in curve], [s for _, s in curve], marker="o", color="#02743B")
        ax.set_xlabel("章节")
        ax.set_ylabel("正面情感概率")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        st.pyplot(fig)

        # 导出作品
        st.subheader("4. 导出作品")
        if st.button("导出完整小说到 output/ 目录", use_container_width=True):
            path = st.session_state.pipeline.export_novel()
            st.success(f"已导出：{path}")

    # 操作日志：直观展示大小模型联动过程（录屏时重点展示）
    st.subheader("联动日志")
    if st.session_state.pipeline.history:
        st.code("\n".join(st.session_state.pipeline.history[-12:]), language=None)
