# -*- coding: utf-8 -*-
"""
小模型训练脚本：训练"书评情感分类"模型。
流程：读CSV -> jieba分词 -> TF-IDF特征提取 -> 逻辑回归训练 -> 评估 -> 保存模型。

数据说明：
- data/sentiment_train.csv / sentiment_test.csv 为内置种子数据（可直接跑通全流程）
- 正式实验请替换为 ChnSentiCorp 数据集（保持 label,text 两列格式即可），
  下载地址见报告：https://huggingface.co/datasets/lansinuote/ChnSentiCorp（可用 hf-mirror.com 镜像）

运行方式：在项目根目录执行  python small_model/train_sentiment.py
"""
import sys
from pathlib import Path

import pandas as pd
import jieba
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 把项目根目录加入模块搜索路径，保证任意目录下都能找到 config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def tokenize(text):
    """中文分词函数：jieba 把句子切成词，再用空格拼接（TF-IDF 的输入格式）。"""
    return " ".join(jieba.lcut(text))


def load_data(path):
    """读取标注数据集，返回（文本列表, 标签列表）。"""
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])          # 去掉空行
    texts = df["text"].astype(str).apply(tokenize)    # 分词后的文本
    labels = df["label"].astype(int)                  # 1=正面 0=负面
    return texts, labels


def train():
    """完整训练流程，最后把模型保存到 models/ 目录。"""
    # 1. 加载训练集和测试集
    train_x, train_y = load_data(config.DATA_DIR / "sentiment_train.csv")
    test_x, test_y = load_data(config.DATA_DIR / "sentiment_test.csv")
    print(f"训练集 {len(train_y)} 条，测试集 {len(test_y)} 条")

    # 2. TF-IDF 向量化：把文本转成数值特征向量
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))  # 同时使用单词和双词特征
    train_vec = vectorizer.fit_transform(train_x)     # 只在训练集上 fit，防止数据泄露
    test_vec = vectorizer.transform(test_x)

    # 3. 训练逻辑回归分类器（经典的小模型基线）
    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_vec, train_y)

    # 4. 在测试集上评估，输出准确率/精确率/召回率/F1
    pred = clf.predict(test_vec)
    print(classification_report(test_y, pred, target_names=["负面", "正面"]))

    # 5. 保存向量化器和分类器到 models/ 目录，供预测时加载
    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, config.MODEL_DIR / "sentiment_vectorizer.pkl")
    joblib.dump(clf, config.MODEL_DIR / "sentiment_clf.pkl")
    print(f"模型已保存到 {config.MODEL_DIR}")


if __name__ == "__main__":
    train()
