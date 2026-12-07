# -*- coding: utf-8 -*-
"""
数据集准备脚本：下载 ChnSentiCorp 中文情感数据集，转换成 label,text 两列格式，
覆盖 data/ 下的种子文件。之后重跑 train_sentiment.py 即可用正式数据训练。

运行方式：在项目根目录执行  python small_model/prepare_dataset.py
"""
import os
import sys
from pathlib import Path

# 把项目根目录加入模块搜索路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 使用国内镜像站下载，避免 HuggingFace 官方站连不上
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import pandas as pd
from datasets import load_dataset

import config


def to_df(split):
    """把 datasets 的一个数据分片转成 label,text 两列的 DataFrame，并清洗无效行。"""
    df = pd.DataFrame(split)[["label", "text"]]
    df = df.dropna(subset=["text", "label"])        # 去掉空行
    df = df[df["label"].isin([0, 1])]               # 只保留 0=负面 1=负面 的有效标签
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str).str.strip() # 去掉首尾空白
    df = df[df["text"] != ""]
    return df


def main():
    print("正在通过 hf-mirror 下载 ChnSentiCorp（首次运行需联网，约几MB）...")
    ds = load_dataset("lansinuote/ChnSentiCorp")    # 官方分片：train / validation / test

    train_df = to_df(ds["train"])
    test_df = to_df(ds["test"])
    if len(test_df) == 0:
        # 个别版本的 test 分片不带标签，此时用 validation 充当测试集
        print("test 分片无有效标签，改用 validation 作为测试集")
        test_df = to_df(ds["validation"])

    train_df.to_csv(config.DATA_DIR / "sentiment_train.csv", index=False, encoding="utf-8")
    test_df.to_csv(config.DATA_DIR / "sentiment_test.csv", index=False, encoding="utf-8")
    print(f"完成：训练集 {len(train_df)} 条，测试集 {len(test_df)} 条")
    print(f"已覆盖保存到 {config.DATA_DIR}")


if __name__ == "__main__":
    main()
