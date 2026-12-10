# -*- coding: utf-8 -*-
"""
大模型调用模块：封装 DeepSeek API，提供小说创作所需的三类能力。
1. generate_outline  生成故事大纲
2. generate_chapter  依据大纲续写章节
3. rewrite_chapter   根据小模型反馈重写章节
"""
import re
import sys
from pathlib import Path

from openai import OpenAI

# 把项目根目录加入模块搜索路径，保证任意目录下都能找到 config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# 创建 OpenAI 客户端（DeepSeek 接口与 OpenAI 格式完全兼容）
_client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)

# 开场白常见开头：问候、客套、对设定的评价等（用于兜底剥离）
_PREAMBLE_PATTERN = re.compile(
    r"^(你好|您好|好的|当然|哈哈|作为|以下|这是我|很高兴|希望|收到|明白了)")


def _strip_preamble(text):
    """兜底清理：剥离开头连续的问候/客套/评价行，从正文第一行开始返回。"""
    clean, skipping = [], True
    for line in text.strip().splitlines():
        if skipping and (not line.strip() or _PREAMBLE_PATTERN.match(line.strip())):
            continue    # 开头部分的空行与客套行直接跳过
        skipping = False
        clean.append(line)
    return "\n".join(clean)


def _chat(messages, temperature, max_tokens):
    """底层通用对话函数：把消息列表发给大模型，返回纯文本回复。"""
    response = _client.chat.completions.create(
        model=config.LLM_MODEL,        # 使用的模型名
        messages=messages,             # 消息列表 [{role, content}, ...]
        temperature=temperature,       # 创意程度
        max_tokens=max_tokens,         # 最大生成长度
    )
    return _strip_preamble(response.choices[0].message.content)


def generate_arc_outline(topic, style, characters, arc_no=1, from_chapter=1,
                         previous_context=None, synopsis=None, temperature=None):
    """
    生成一条故事线的大纲（按故事线连载推进，不再一次性生成全书固定章节）。
    arc_no=1：生成开局故事线，包含世界观与核心冲突。
    arc_no>1：承接 previous_context（已有故事线大纲 + 近期章节梗概）生成后续故事线。
    synopsis: 用户给定的本故事线情节梗概（大纲围绕其展开，可留空）。
    from_chapter：本故事线的起始章节号（全书章节连续编号）。
    """
    head = (
        f"你是一位网络小说作家。请为小说的第{arc_no}条故事线生成大纲：\n"
        f"- 题材：{topic}\n"
        f"- 文风：{style}\n"
        f"- 人物与背景设定：{characters}\n"
    )
    if synopsis:
        head += f"- 本故事线情节梗概（大纲必须围绕该梗概展开）：{synopsis}\n"
    if arc_no == 1:
        body = (
            "大纲要求：先给出世界观介绍与核心冲突，然后规划本故事线的4-6章，"
            "每章一行，格式为：第N章 标题：一句话剧情概述（章节号从"
            f"第{from_chapter}章开始连续编号）。故事线结尾应留有悬念或转折，便于下一条故事线承接。\n"
        )
    else:
        body = (
            f"已有的故事线大纲与近期剧情如下：\n{previous_context}\n\n"
            f"大纲要求：承接前文剧情与人物状态，规划本故事线的4-6章，每章一行，"
            f"格式为：第N章 标题：一句话剧情概述（章节号从第{from_chapter}章开始连续编号）。"
            f"故事线结尾留有悬念，便于继续连载。\n"
        )
    tail = "输出要求：直接输出大纲正文，禁止输出任何问候语、对设定的评价、创作意图说明等前言或结语。"
    messages = [{"role": "user", "content": head + body + tail}]
    return _chat(messages, temperature or config.DEFAULT_TEMPERATURE, config.DEFAULT_MAX_TOKENS)


def generate_chapter(arc_outline, chapter_no, chapter_plan, characters=None, temperature=None,
                     summaries=None, is_final=False):
    """
    续写某一章正文。
    arc_outline: 当前故事线大纲; chapter_no: 章节号; chapter_plan: 本章剧情要点/启发式输入
    characters: 人物与背景设定（每次实时注入，中途修改设定后下一章立即生效）
    summaries: 最近几章的前情梗概列表（连载模式用于衔接）
    is_final: 是否为最终章（收尾模式注入收束指令）
    """
    system_prompt = "你是一位中文网络小说作家，文笔流畅、情节紧凑，章节之间前后呼应。"
    # 人物与背景设定块：保证人物性格与世界观前后一致
    char_block = (f"人物与背景设定（保持人物性格与世界观前后一致）：\n{characters}\n\n"
                  if characters else "")
    # 前情梗概块：只给最近几章的一句话概述，保证衔接又不撑爆上下文
    summary_block = ""
    if summaries:
        summary_block = "前情梗概（仅供衔接参考，不要复述）：\n" + "\n".join(summaries) + "\n\n"
    # 收尾块：最终章需要收束所有伏笔
    final_block = "这是全书的最终章：请收束前文所有伏笔，写出完整结局，正文1000-1500字。\n\n" if is_final else ""
    user_prompt = (
        f"本故事线大纲如下：\n{arc_outline}\n\n"
        f"{char_block}"
        f"{summary_block}"
        f"{final_block}"
        f"请写第{chapter_no}章正文，本章剧情要点与启发式要求：{chapter_plan or '按大纲自行推进'}\n"
        f"正文长度约800-1200字。正文结束后另起一行，以【本章梗概】开头，"
        f"用不超过80字概括本章剧情（该行不属于正文，供后续章节衔接使用）。"
        f"除正文与梗概行外，不要输出任何解释。"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _chat(messages, temperature or config.DEFAULT_TEMPERATURE, config.DEFAULT_MAX_TOKENS)


def rewrite_chapter(original_text, feedback, temperature=None):
    """
    根据小模型的评估反馈重写章节。
    original_text: 原章节文本; feedback: 小模型给出的修改意见
    """
    prompt = (
        f"以下是一章小说正文，评审系统给出了修改意见，请按意见重写这一章，"
        f"保持原有情节框架不变：\n\n【原文】\n{original_text}\n\n"
        f"【修改意见】\n{feedback}\n\n直接输出重写后的正文。"
    )
    messages = [{"role": "user", "content": prompt}]
    return _chat(messages, temperature or config.DEFAULT_TEMPERATURE, config.DEFAULT_MAX_TOKENS)
