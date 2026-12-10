# -*- coding: utf-8 -*-
"""
联动 pipeline：串联大模型（生成）与小模型（评估）的核心业务逻辑。
流程：大纲 -> 逐章生成 -> 小模型评分 -> 低于阈值则带反馈自动重写 -> 输出最终稿。
这就是任务书要求的"大模型基础支撑 + 小模型联动调优"。
"""
import sys
import datetime
import re
from pathlib import Path

# 把项目根目录加入模块搜索路径，保证从 app/ 等目录启动时也能导入
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm import llm_client
from small_model import evaluator

import config


class NovelPipeline:
    """一部小说的完整创作流程管理器，保存大纲和所有章节，供界面展示与导出。"""

    def __init__(self):
        self.arcs = []                   # 故事线列表 [{no, start_no, text, chapter_count}]
        self.finished = False            # 是否已收尾
        self.chapters = []               # 章节列表 [{no, text, summary, eval, rewritten}]
        self.history = []                # 操作日志（报告里可截图）

    def _log(self, message):
        """记录一条带时间戳的日志。"""
        self.history.append(f"[{datetime.datetime.now():%H:%M:%S}] {message}")

    @property
    def current_arc(self):
        """返回当前（最新一条）故事线，没有则返回 None。"""
        return self.arcs[-1] if self.arcs else None

    @staticmethod
    def _count_chapters(text, start_no):
        """统计一条故事线大纲里规划了多少章（按"第N章"标记的最大章节号推算）。"""
        nums = [int(m) for m in re.findall(r"第(\d+)章", text)]
        return (max(nums) - start_no + 1) if nums else 5

    def create_arc_outline(self, topic, style, characters, synopsis, temperature):
        """
        生成一条故事线的大纲：第一条含世界观与核心冲突，
        后续条目自动携带"上一条大纲 + 近期章节梗概"作为承接上下文。
        synopsis 为用户给定的本故事线情节梗概（可留空）。
        """
        arc_no = len(self.arcs) + 1
        previous_context = None
        if arc_no == 1:
            from_chapter = 1
        else:
            last = self.arcs[-1]
            from_chapter = last["start_no"] + last["chapter_count"]
            recent = [f"第{c['no']}章：{c['summary']}"
                      for c in sorted(self.chapters, key=lambda c: c["no"])[-3:]
                      if c.get("summary")]
            previous_context = (f"上一条故事线大纲：\n{last['text']}\n\n近期剧情：\n"
                                + "\n".join(recent))
        text = llm_client.generate_arc_outline(topic, style, characters, arc_no,
                                               from_chapter, previous_context,
                                               synopsis, temperature)
        arc = {"no": arc_no, "start_no": from_chapter, "text": text,
               "chapter_count": self._count_chapters(text, from_chapter)}
        self.arcs.append(arc)
        self._log(f"生成第{arc_no}条故事线大纲（第{from_chapter}章起，规划约{arc['chapter_count']}章）")
        return arc

    def write_chapter(self, chapter_no, chapter_plan, temperature, final=False, characters=None):
        """
        第二步：生成一章，并用小模型评估，不达标自动重写。
        chapter_plan 为用户输入的本章剧情要点/启发式输入（可留空）。
        characters 为人物与背景设定（界面每次实时传入，中途修改下一章即生效）。
        final=True 时本章为全书最终章（收尾模式）。
        返回：(最终章节文本, 评估结果, 是否发生过重写)
        """
        # 1. 收集最近3章的前情梗概，供大模型衔接
        past = sorted(self.chapters, key=lambda c: c["no"])
        summaries = [f"第{c['no']}章：{c['summary']}" for c in past[-3:] if c.get("summary")]

        # 2. 大模型生成初稿（携带当前故事线大纲）
        arc = self.current_arc
        mode = "最终章" if final else "连载续写"
        self._log(f"第{chapter_no}章：大模型生成初稿（{mode}，携带前情 {len(summaries)} 条）")
        text = llm_client.generate_chapter(
            arc["text"] if arc else "", chapter_no, chapter_plan, characters, temperature,
            summaries=summaries, is_final=final)

        # 3. 解析【本章梗概】：正文与梗概分离，梗概留给后续章节衔接
        summary = ""
        if "【本章梗概】" in text:
            text, _, summary = text.partition("【本章梗概】")
            text, summary = text.strip(), summary.strip()

        # 4. 小模型评估初稿
        result = evaluator.evaluate(text)
        self._log(f"第{chapter_no}章初稿评分 {result['score']}（阈值 {config.SCORE_THRESHOLD}）")

        # 5. 联动调优：评分低于阈值 -> 把小模型的修改意见发回给大模型重写
        rewritten = False
        if result["score"] < config.SCORE_THRESHOLD:
            self._log(f"第{chapter_no}章评分不足，携带反馈自动重写")
            text = llm_client.rewrite_chapter(text, result["feedback"], temperature)
            result = evaluator.evaluate(text)   # 重写后再次评估
            rewritten = True
            self._log(f"第{chapter_no}章重写后评分 {result['score']}")

        # 6. 保存本章结果；收尾模式更新完结状态
        chapter = {"no": chapter_no, "text": text, "summary": summary,
                   "eval": result, "rewritten": rewritten}
        self.chapters = [c for c in self.chapters if c["no"] != chapter_no] + [chapter]
        self.chapters.sort(key=lambda c: c["no"])
        if final:
            self.finished = True
            self._log("全书收尾完成，已完结")
        return text, result, rewritten

    def sentiment_curve(self):
        """返回各章情感得分列表，用于画全书情感曲线图。"""
        return [(c["no"], c["eval"]["confidence"]) for c in sorted(self.chapters, key=lambda c: c["no"])]

    def export_novel(self):
        """把全部故事线大纲和章节拼接成完整文本，导出到 output/ 目录。"""
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        parts = []
        for arc in self.arcs:
            parts.append(f"\n\n{'=' * 30}\n第{arc['no']}条故事线大纲\n{'=' * 30}\n{arc['text']}")
        for c in sorted(self.chapters, key=lambda c: c["no"]):
            parts.append(f"\n\n{'=' * 30}\n第{c['no']}章\n{'=' * 30}\n{c['text']}")
        full_text = "".join(parts)
        path = config.OUTPUT_DIR / f"novel_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
        path.write_text(full_text, encoding="utf-8")
        self._log(f"作品已导出：{path}")
        return path
