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
    characters = st.text_area("人物与背景设定",
                              "背景：灵气复苏的现代世界，宗门林立\n林尘：落魄少年，觉醒神秘古塔，逆天崛起",
                              height=110)
    arc_synopsis = st.text_area("本故事线情节梗概（可留空，由大模型自行发挥）", "", height=80)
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
        st.subheader("1. 生成故事线大纲")
        pipeline = st.session_state.pipeline
        arc = pipeline.current_arc
        # 按钮文案随进度变化：第一条 / 第 N 条故事线
        if arc is None:
            btn_label = "🪄 生成第 1 条故事线大纲"
        else:
            btn_label = f"🪄 生成第 {len(pipeline.arcs) + 1} 条故事线大纲"
        if st.button(btn_label, use_container_width=True, disabled=pipeline.finished):
            with st.spinner("大模型正在构思故事线..."):
                pipeline.create_arc_outline(topic, style, characters, arc_synopsis, temperature)
            st.rerun()
        if arc:
            # 当前故事线进度：按章节号区间统计已写章数
            written = len([c for c in pipeline.chapters
                           if arc["start_no"] <= c["no"] < arc["start_no"] + arc["chapter_count"]])
            progress = f"当前故事线：第{arc['start_no']}章起，规划 {arc['chapter_count']} 章，已写 {written} 章"
            if written >= arc["chapter_count"]:
                st.success(progress + "——已写满，可生成下一条故事线继续连载", icon="📌")
            else:
                st.caption(progress)
            with st.container(border=True):
                st.markdown(arc["text"])
        else:
            st.caption("尚无大纲：填写左侧设定后点击上方按钮生成。")
        # 折叠查看此前已完结的故事线大纲
        if len(pipeline.arcs) > 1:
            with st.expander("查看此前故事线的大纲"):
                for a in pipeline.arcs[:-1]:
                    st.markdown(f"**第{a['no']}条故事线**（第{a['start_no']}章起，共 {a['chapter_count']} 章）")
                    st.markdown(a["text"])
                    st.divider()

    with right:
        st.subheader("2. 续写章节")
        # 连载模式：开启=无限续写（超出大纲自动扩纲）；关闭=下一次生成为最终章
        serial = st.toggle("连载模式", value=True,
                           help="开启后可无限续写；关闭后下一次生成将收束伏笔，写出全书结局")
        is_final = not serial
        if is_final:
            st.info("下一次生成为**最终章**：模型会收束全部伏笔并写出结局，完成后作品锁定。", icon="🏁")
        if st.session_state.pipeline.finished:
            st.success(f"全书已完结，共 {len(st.session_state.pipeline.chapters)} 章。可在「作品与日志」导出。", icon="📚")

        next_no = (max(c["no"] for c in st.session_state.pipeline.chapters) + 1
                   if st.session_state.pipeline.chapters else 1)
        chapter_no = st.number_input("章节号", 1, 999, next_no,
                                     disabled=st.session_state.pipeline.finished)
        chapter_plan = st.text_input("本章剧情要点 / 启发式输入（可留空，按大纲推进）", "",
                                     disabled=st.session_state.pipeline.finished)
        if st.button("📝 生成本章（含小模型评审）", use_container_width=True,
                     disabled=not pipeline.arcs or pipeline.finished):
            with st.status("大模型生成中，随后小模型评审...", expanded=False) as status:
                text, result, rewritten = st.session_state.pipeline.write_chapter(
                    int(chapter_no), chapter_plan, temperature, final=is_final,
                    characters=characters)
                label = f"第{chapter_no}章完成，评分 {result['score']}"
                if rewritten:
                    label += "（已自动重写）"
                if is_final:
                    label += " · 全书完结"
                status.update(label=label, state="complete", expanded=False)
            st.rerun()
        if st.session_state.pipeline.chapters:
            latest = max(st.session_state.pipeline.chapters, key=lambda c: c["no"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("最新章节综合分", latest["eval"]["score"],
                      delta="已重写" if latest["rewritten"] else None)
            m2.metric("重复率", f"{latest['eval']['repetition']:.2f}")
            m3.metric("字数", latest["eval"]["length"])
            m4.metric("已完成章节", f"{len(st.session_state.pipeline.chapters)} 章")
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
