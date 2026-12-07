# -*- coding: utf-8 -*-
"""
大模型调用模块：封装 DeepSeek API，提供小说创作所需的三类能力。
1. generate_outline  生成故事大纲
2. generate_chapter  依据大纲续写章节
3. rewrite_chapter   根据小模型反馈重写章节
"""
import sys
from pathlib import Path

from openai import OpenAI

# 把项目根目录加入模块搜索路径，保证任意目录下都能找到 config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# 创建 OpenAI 客户端（DeepSeek 接口与 OpenAI 格式完全兼容）
_client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)


def _chat(messages, temperature, max_tokens):
    """底层通用对话函数：把消息列表发给大模型，返回纯文本回复。"""
    response = _client.chat.completions.create(
        model=config.LLM_MODEL,        # 使用的模型名
        messages=messages,             # 消息列表 [{role, content}, ...]
        temperature=temperature,       # 创意程度
        max_tokens=max_tokens,         # 最大生成长度
    )
    return response.choices[0].message.content


def generate_outline(topic, style, characters, temperature=None):
    """
    生成故事大纲。
    topic: 题材（如"东方玄幻"）; style: 文风（如"热血"）
    characters: 人物设定文本; 返回: 大纲字符串
    """
    prompt = (
        f"你是一位网络小说作家。请根据以下设定生成一部小说的大纲：\n"
        f"- 题材：{topic}\n"
        f"- 文风：{style}\n"
        f"- 主要人物：{characters}\n"
        f"大纲要求：包含世界观介绍、核心冲突、共8章的章节标题和每章一句话剧情概述。"
    )
    messages = [{"role": "user", "content": prompt}]
    return _chat(messages, temperature or config.DEFAULT_TEMPERATURE, config.DEFAULT_MAX_TOKENS)


def generate_chapter(outline, chapter_no, chapter_plan, inspiration, temperature=None):
    """
    续写某一章正文。
    outline: 全书大纲; chapter_no: 章节号; chapter_plan: 本章剧情
    inspiration: 用户输入的启发式文本（可自定义情节走向）
    """
    system_prompt = "你是一位中文网络小说作家，文笔流畅、情节紧凑。"
    user_prompt = (
        f"全书大纲如下：\n{outline}\n\n"
        f"请写第{chapter_no}章正文，本章剧情要点：{chapter_plan}\n"
        f"用户补充的情节要求（必须遵循）：{inspiration or '无'}\n"
        f"正文长度约800-1200字，直接输出正文，不要输出章节号以外的解释。"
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
