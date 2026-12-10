# -*- coding: utf-8 -*-
"""
人工样本构建脚本（领域适配·路线B）：
把人工收集的小说精选段落文本（如 1.txt）转换成 label=1 的正面训练样本。
处理流程：读取 -> 去除章节标题等噪声行 -> 相邻段落合并成样本 -> 长样本切分 -> 去重 -> 保存CSV。

运行方式：在项目根目录执行
  python small_model/build_manual_samples.py <输入文本路径>
默认输入 data/source/1.txt，输出 data/manual_positive.csv（label,text 两列格式）。
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# 单条样本的长度范围（字符数）：太短没有语义信息，太长超出句子级情感判断需要
MIN_LEN, MAX_LEN = 60, 500
# 章节标题行，兼容两种格式："一、胡八一与胖子重逢" 和 "1. 破庙避雨"
HEADER_PATTERN = re.compile(r"^(?:[一二三四五六七八九十0-9]+\s*、|\d+\s*[.．]\s*\S)")
# 纯省略号/分隔符行
NOISE_PATTERN = re.compile(r"^[.。…/\\]+$")


def read_text(path):
    """读取文本文件，自动兼容 UTF-8 和 GBK 两种常见编码。"""
    for encoding in ("utf-8", "gbk"):
        try:
            return Path(path).read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法识别文件编码：{path}")


def clean_paragraphs(raw_text):
    """清洗单行噪声：去标题、去噪声行、去空行（仅用于统计，样本切分用 split_sections）。"""
    paragraphs = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:                                  # 空行
            continue
        if HEADER_PATTERN.match(line):                # 章节标题
            continue
        if NOISE_PATTERN.match(line):                 # 分隔符/省略号
            continue
        paragraphs.append(line)
    return paragraphs


def split_long(text):
    """把超过 MAX_LEN 的长段落按句子边界切成多条样本。"""
    sentences = re.split(r"(?<=[。！？])", text)      # 保留句末标点的切分
    chunks, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) <= MAX_LEN:
            buf += s
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return chunks


def split_sections(raw_text):
    """
    按边界切分语料：章节标题（一、二、...）和 // 分隔符都是硬边界。
    每个边界之间的内容是一个独立样本块，绝不跨块合并。
    标题行本身丢弃，// 分隔符丢弃。
    """
    sections, buf = [], []
    for line in raw_text.splitlines():
        line = line.strip()
        is_boundary = HEADER_PATTERN.match(line) or line.startswith("//")
        if is_boundary:
            if buf:
                sections.append("\n".join(buf))
                buf = []
            continue
        if not line:                                   # 空行
            continue
        if NOISE_PATTERN.match(line):                  # 纯省略号等噪声行
            continue
        buf.append(line)
    if buf:
        sections.append("\n".join(buf))
    return sections


def build_samples(sections):
    """每个样本块直接成为一条样本；超长块按句子边界切分，过短块丢弃。"""
    samples = []
    for sec in sections:
        if len(sec) > MAX_LEN:                         # 超长块：切分成多条
            samples.extend(split_long(sec))
        elif len(sec) >= MIN_LEN:
            samples.append(sec)
    return samples


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else config.DATA_DIR / "source" / "1.txt"
    # 输出文件名可通过第二个参数指定，便于区分人工样本与AI仿写样本
    out = config.DATA_DIR / (sys.argv[2] if len(sys.argv) > 2 else "manual_positive.csv")
    raw = read_text(src)

    sections = split_sections(raw)
    samples = build_samples(sections)
    samples = list(dict.fromkeys(samples))            # 按原顺序去重
    # 二次过滤：过短或重复率过高的无效样本
    samples = [s for s in samples if MIN_LEN <= len(s) <= MAX_LEN]

    df = pd.DataFrame({"label": 1, "text": samples})
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"输入：{src}")
    print(f"样本块 {len(sections)} 个 -> 有效正面样本 {len(df)} 条")
    print(f"平均长度 {df['text'].str.len().mean():.0f} 字，最短 {df['text'].str.len().min()} 字，最长 {df['text'].str.len().max()} 字")
    print(f"已保存：{out}")


if __name__ == "__main__":
    main()
