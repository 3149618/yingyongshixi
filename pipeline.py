# -*- coding: utf-8 -*-
"""
联动 pipeline：串联大模型（生成）与小模型（评估）的核心业务逻辑。
流程：大纲 -> 逐章生成 -> 小模型评分 -> 低于阈值则带反馈自动重写 -> 输出最终稿。
这就是任务书要求的"大模型基础支撑 + 小模型联动调优"。
"""
import sys
import datetime
from pathlib import Path

# 把项目根目录加入模块搜索路径，保证从 app/ 等目录启动时也能导入
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm import llm_client
from small_model import evaluator

import config


class NovelPipeline:
    """一部小说的完整创作流程管理器，保存大纲和所有章节，供界面展示与导出。"""

    def __init__(self):
        self.outline = ""        # 全书大纲文本
        self.chapters = []       # 章节列表 [{no, text, eval, rewritten}]
        self.history = []        # 操作日志（报告里可截图）

    def _log(self, message):
        """记录一条带时间戳的日志。"""
        self.history.append(f"[{datetime.datetime.now():%H:%M:%S}] {message}")

    def create_outline(self, topic, style, characters, temperature):
        """第一步：调用大模型生成全书大纲。"""
        self._log(f"生成大纲：题材={topic}，文风={style}")
        self.outline = llm_client.generate_outline(topic, style, characters, temperature)
        return self.outline

    def write_chapter(self, chapter_no, chapter_plan, inspiration, temperature):
        """
        第二步：生成一章，并用小模型评估，不达标自动重写。
        返回：(最终章节文本, 评估结果, 是否发生过重写)
        """
        # 1. 大模型生成初稿
        self._log(f"第{chapter_no}章：大模型生成初稿")
        text = llm_client.generate_chapter(
            self.outline, chapter_no, chapter_plan, inspiration, temperature)

        # 2. 小模型评估初稿
        result = evaluator.evaluate(text)
        self._log(f"第{chapter_no}章初稿评分 {result['score']}（阈值 {config.SCORE_THRESHOLD}）")

        # 3. 联动调优：评分低于阈值 -> 把小模型的修改意见发回给大模型重写
        rewritten = False
        if result["score"] < config.SCORE_THRESHOLD:
            self._log(f"第{chapter_no}章评分不足，携带反馈自动重写")
            text = llm_client.rewrite_chapter(text, result["feedback"], temperature)
            result = evaluator.evaluate(text)   # 重写后再次评估
            rewritten = True
            self._log(f"第{chapter_no}章重写后评分 {result['score']}")

        # 4. 保存本章结果
        chapter = {"no": chapter_no, "text": text, "eval": result, "rewritten": rewritten}
        self.chapters = [c for c in self.chapters if c["no"] != chapter_no] + [chapter]
        self.chapters.sort(key=lambda c: c["no"])
        return text, result, rewritten

    def sentiment_curve(self):
        """返回各章情感得分列表，用于画全书情感曲线图。"""
        return [(c["no"], c["eval"]["confidence"]) for c in sorted(self.chapters, key=lambda c: c["no"])]

    def export_novel(self):
        """把大纲和全部章节拼接成完整文本，导出到 output/ 目录。"""
        config.OUTPUT_DIR.mkdir(exist_ok=True)
        parts = ["=" * 30 + "\n故事大纲\n" + "=" * 30, self.outline]
        for c in sorted(self.chapters, key=lambda c: c["no"]):
            parts.append(f"\n\n{'=' * 30}\n第{c['no']}章\n{'=' * 30}\n{c['text']}")
        full_text = "".join(parts)
        path = config.OUTPUT_DIR / f"novel_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
        path.write_text(full_text, encoding="utf-8")
        self._log(f"作品已导出：{path}")
        return path
