# -*- coding: utf-8 -*-
"""
小模型评估模块：加载训练好的情感分类模型，对生成的章节做质量评估。
输出：情感倾向、置信度评分(0~1)、以及可执行的修改意见（反馈给大模型重写用）。
"""
import sys
from pathlib import Path

import jieba
import joblib

# 把项目根目录加入模块搜索路径，保证任意目录下都能找到 config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# 模块加载时只读一次模型文件，之后所有调用复用（提速）
_vectorizer = None
_clf = None


def _load_model():
    """延迟加载：第一次调用时才从磁盘加载模型，避免启动卡顿。"""
    global _vectorizer, _clf
    if _clf is None:
        _vectorizer = joblib.load(config.MODEL_DIR / "sentiment_vectorizer.pkl")
        _clf = joblib.load(config.MODEL_DIR / "sentiment_clf.pkl")


def _repetition_ratio(text, n=4):
    """计算文本中重复的n字片段占比，占比高说明大模型在原地绕圈（注水）。"""
    grams = [text[i:i + n] for i in range(0, len(text) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)   # 越低越好


def evaluate(text):
    """
    评估一章文本，返回评估结果字典：
    - sentiment: 情感倾向（正面/负面）
    - confidence: 小模型判定的置信度 0~1
    - repetition: 重复率 0~1（越低越好）
    - length: 字数
    - score: 综合质量分 0~1（用于和阈值比较，决定是否重写）
    - feedback: 给大模型的修改意见字符串
    """
    _load_model()

    # 1. 质量分类：小模型（在"精彩/注水"标注上训练）给出高质量概率
    vec = _vectorizer.transform([" ".join(jieba.lcut(text))])
    prob = _clf.predict_proba(vec)[0]
    positive_prob = float(prob[1])   # 正类概率，此处语义是"判为高质量的概率"

    # 2. 统计指标
    repetition = _repetition_ratio(text)
    length = len(text)

    # 3. 综合评分 = 情感正面度 * 0.7 + 内容紧凑度(1-重复率) * 0.3
    score = positive_prob * 0.7 + (1 - repetition) * 0.3

    # 4. 根据弱项生成具体修改意见（反馈给大模型）
    feedback_items = []
    if positive_prob < 0.6:
        feedback_items.append("质量评分偏低，请增强情节推进、细节描写与画面感")
    if repetition > 0.5:
        feedback_items.append("文字重复率偏高，请删减冗余表述，推动情节前进")
    if length < 500:
        feedback_items.append("篇幅过短，请补充细节描写将正文扩充到800字以上")
    if not feedback_items:
        feedback_items.append("整体质量达标，保持当前风格即可")

    return {
        "sentiment": "正面" if positive_prob >= 0.5 else "负面",
        "confidence": round(positive_prob, 4),
        "repetition": round(repetition, 4),
        "length": length,
        "score": round(score, 4),
        "feedback": "；".join(feedback_items),
    }
