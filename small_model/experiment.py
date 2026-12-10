# -*- coding: utf-8 -*-
"""
领域适配对比实验脚本：
1. 划分领域数据：人工精选正面留出100条 + 负面留出100条做领域测试集（不参与训练），
   其余领域数据与 ChnSentiCorp 混合成领域训练集。
2. 训练两版模型：
   - 基线模型：只用 ChnSentiCorp（评论语料）训练
   - 领域模型：ChnSentiCorp + 领域数据混合训练
3. 两版模型分别在两套测试集上评估，输出四格对比表。

运行方式：在项目根目录执行  python small_model/experiment.py
"""
import sys
from pathlib import Path

import pandas as pd
import jieba
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from small_model.train_sentiment import load_data

TEST_POS_N = 100    # 领域测试集留出的正面样本数（取自人工精选）
TEST_NEG_N = 100    # 领域测试集留出的负面样本数


def build_domain_split():
    """划分领域训练/测试集，并落盘保存（固定随机种子保证可复现）。"""
    manual_pos = pd.read_csv(config.DATA_DIR / "manual_positive.csv")   # 人工精选122条
    ai_pos = pd.read_csv(config.DATA_DIR / "ai_positive.csv")           # AI仿写500条
    neg = pd.read_csv(config.DATA_DIR / "ai_negative.csv")              # 负面600条

    # 人工精选里留 100 条做测试（测试集质量最高、最贴近真实场景）
    pos_test = manual_pos.sample(n=TEST_POS_N, random_state=2026)
    pos_train = manual_pos.drop(pos_test.index)
    # 负面里留 100 条做测试
    neg_test = neg.sample(n=TEST_NEG_N, random_state=2026)
    neg_train = neg.drop(neg_test.index)

    domain_test = pd.concat([pos_test, neg_test], ignore_index=True)
    domain_train = pd.concat([pos_train, ai_pos, neg_train], ignore_index=True)

    domain_test = domain_test.sample(frac=1, random_state=2026).reset_index(drop=True)
    domain_train.to_csv(config.DATA_DIR / "domain_train.csv", index=False, encoding="utf-8")
    domain_test.to_csv(config.DATA_DIR / "domain_test.csv", index=False, encoding="utf-8")
    print(f"领域训练集 {len(domain_train)} 条（人工正面 {len(pos_train)} + AI仿写 {len(ai_pos)}"
          f" + 负面 {len(neg_train)}）")
    print(f"领域测试集 {len(domain_test)} 条（人工正面 {TEST_POS_N} + 负面 {TEST_NEG_N}）")
    return domain_train, domain_test


def train_model(train_texts, train_labels):
    """训练一版模型：jieba分词 -> TF-IDF -> 逻辑回归。"""
    vec = TfidfVectorizer(ngram_range=(1, 2))
    x = vec.fit_transform(train_texts)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x, train_labels)
    return vec, clf


def evaluate(vec, clf, texts, labels, name):
    """在一套测试集上评估，返回准确率，并打印分类报告。"""
    x = vec.transform(texts)
    pred = clf.predict(x)
    acc = accuracy_score(labels, pred)
    print(f"\n===== {name}（准确率 {acc:.4f}，共 {len(labels)} 条）=====")
    print(classification_report(labels, pred, target_names=["负面", "正面"], digits=3))
    return acc


def main():
    # 1. 数据准备
    chn_train_x, chn_train_y = load_data(config.DATA_DIR / "sentiment_train.csv")
    chn_test_x, chn_test_y = load_data(config.DATA_DIR / "sentiment_test.csv")
    domain_train, domain_test = build_domain_split()

    # 2. 训练基线模型（仅评论语料），保存为 baseline_*.pkl
    base_vec, base_clf = train_model(chn_train_x, chn_train_y)
    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(base_vec, config.MODEL_DIR / "baseline_vectorizer.pkl")
    joblib.dump(base_clf, config.MODEL_DIR / "baseline_clf.pkl")

    # 3. 训练领域模型（评论语料 + 领域数据），保存为正式部署模型 sentiment_*.pkl
    mix_x = pd.concat([chn_train_x, domain_train["text"].astype(str).apply(
        lambda s: " ".join(jieba.lcut(s)))], ignore_index=True)
    mix_y = pd.concat([chn_train_y, domain_train["label"].astype(int)], ignore_index=True)
    dom_vec, dom_clf = train_model(mix_x, mix_y)
    joblib.dump(dom_vec, config.MODEL_DIR / "sentiment_vectorizer.pkl")
    joblib.dump(dom_clf, config.MODEL_DIR / "sentiment_clf.pkl")

    # 4. 两版模型在两套测试集上交叉评估
    domain_test_x = domain_test["text"].astype(str).apply(
        lambda s: " ".join(jieba.lcut(s)))
    domain_test_y = domain_test["label"].astype(int)
    results = {
        "基线模型 / ChnSentiCorp测试集": evaluate(base_vec, base_clf, chn_test_x, chn_test_y, "基线模型 @ ChnSentiCorp"),
        "基线模型 / 领域测试集": evaluate(base_vec, base_clf, domain_test_x, domain_test_y, "基线模型 @ 领域"),
        "领域模型 / ChnSentiCorp测试集": evaluate(dom_vec, dom_clf, chn_test_x, chn_test_y, "领域模型 @ ChnSentiCorp"),
        "领域模型 / 领域测试集": evaluate(dom_vec, dom_clf, domain_test_x, domain_test_y, "领域模型 @ 领域"),
    }

    # 5. 汇总四格对比表
    print("\n" + "=" * 52)
    print(f"{'对比结果':^48}")
    print("=" * 52)
    print(f"{'模型':<10}{'ChnSentiCorp测试集':>18}{'领域测试集':>16}")
    print(f"{'基线模型':<10}{results['基线模型 / ChnSentiCorp测试集']:>16.4f}{results['基线模型 / 领域测试集']:>14.4f}")
    print(f"{'领域模型':<10}{results['领域模型 / ChnSentiCorp测试集']:>16.4f}{results['领域模型 / 领域测试集']:>14.4f}")
    print("=" * 52)
    print("部署模型已更新为领域模型（models/sentiment_*.pkl），系统即刻生效")


if __name__ == "__main__":
    main()
