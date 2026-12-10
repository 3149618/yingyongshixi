# -*- coding: utf-8 -*-
"""
本地负面样本生成器（无需联网和API密钥）：
用"手写语料池 + 随机重组"的方式批量生成注水段落。
设计依据：真实网文注水文本身就是高度套路化的（复读句式、车轱辘对白、景物罗列），
因此用丰富的手写句池做受控重组，可以大量产出贴合领域的负面样本。
生成后自动与已有负面样本去重、合并、打乱，写回 data/ai_negative.csv。

运行方式：在项目根目录执行
  python small_model/generate_negative.py            # 默认补到 600 条
  python small_model/generate_negative.py 800        # 补到 800 条
"""
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

random.seed(2026)   # 固定随机种子，保证结果可复现（报告里可写明）

# ================= 语料池（全部手写，避免ASCII标点以便CSV安全） =================

# 流水账型：身份 + 早/午/晚活动 + 收尾
ROLES = ["弟子", "伙计", "艄公", "兵卒", "学子", "账房", "马夫", "杂役", "药童", "更夫",
         "渔夫", "猎户", "绣娘", "铁匠", "货郎", "寺僧", "店小二", "坊工", "门房", "驿丞"]
MORNING = ["晨起练功一个时辰", "辰时起来开门迎客", "天不亮就起身出海", "卯时点卯站班",
           "清早挑水扫地", "早起喂马刷马", "辰时开炉生火", "一早背书习字",
           "清晨洒扫殿宇", "日出后出摊摆货"]
NOON = ["中午吃饭歇晌", "午后照旧做事", "下午接着干活", "午间吃干粮守摊", "过午誊账写单"]
EVENING = ["傍晚收工闭门", "天黑点灯吃饭", "酉时关门歇业", "日落归洞打坐", "掌灯后核账收工"]
DIARY_TAILS = ["日子一天天过去，什么也没发生。", "一月过去，一切照旧。",
               "周而复始，谁也没遇见什么新鲜事。", "日子长得像一条直路，看不见岔口。"]

# 重复型：动作 + 复读短语 + 收尾
ACTS = ["抄书", "绣花", "练剑", "撞钟", "晒药", "描红", "舂米", "切药", "数台阶", "抄账",
        "补网", "劈柴", "拉风箱", "纺线", "磨墨", "推碾", "擦枪", "擦甲", "编筐", "筛米",
        "挑水", "敲磬", "糊灯笼", "捆柴", "铡草", "凿石", "纳鞋底", "卷经幡", "擦窗", "码柴"]
REP_PHRASES = ["一遍，又一遍，再一遍。", "一下，又一下，下下都一样。",
               "做了很久很久，还在做。", "做了千百遍，还在做。"]
REP_TAILS = ["东西还是那个东西，动作还是那个动作。", "天黑了又亮了，他还在做。",
             "日头挪了半天，活还是没干到头。", "手上的活没停，心里什么也没想。"]

# 空洞对白型：话题 + 问句池 + 答句池 + 收尾
QA_TOPICS = ["拜师", "赶考", "寻药", "比武", "送货", "过堂", "下棋", "出海", "求医", "借书",
             "渡河", "筑城", "点兵", "织布", "攻山", "守塔", "运粮", "开窑", "赎当", "修渠",
             "赴任", "抄经", "镖期", "祭灶", "换防"]
QA_Q = ["{t}要多久？", "{t}能成吗？", "何时开始{t}？", "{t}的事有着落了吗？",
        "{t}要花多少？", "先做哪一步？", "{t}几时能完？", "这次{t}稳吗？",
        "{t}要注意什么？", "还差多少？"]
QA_A = ["到时候就知道了。", "不好说。", "看情况。", "快了。", "再说。", "差不多了。",
        "该多少是多少。", "到了自然就到了。", "先等等。", "未必。", "该来总会来。", "急不得。"]
QA_TAILS = ["两人说了半天，谁也没说出个结果。", "问来问去，还是原来那几句话。",
            "话说完了，事情还停在原地。", "一句来回一句，半晌也没个准话。"]

# 景物堆砌型：场景开头 + 通用填充句（罗列式景物的本质就是通用句拼贴）
SCENES = ["谷底有一条小溪，溪水很清，清得能看见水底的石头，石头有大有小。"]
SCENES = [
    "山涧里水声不断，涧石湿滑，青苔一片连着一片。",
    "古镇的青石板路被磨得发亮，两侧木门斑斑驳驳。",
    "雪原白得晃眼，风卷着雪沫，扬起来，落下去。",
    "港口的水面浮着油花，缆桩上的铁链锈成一块。",
    "竹林里光斑点点，竹叶沙沙地翻，翻过来又翻过去。",
    "城墙根下砖缝里长着枯草，墙头的旗子有气无力地垂着。",
    "谷仓里堆着麻袋，一摞挨着一摞，袋口的绳子勒出深深的印。",
    "灯塔立在礁石上，塔身的白漆一块块剥落。",
    "废园里荒草齐膝，断石上爬满了藤。",
    "渡口泊着几条旧船，船头的漆褪成了木色。",
    "书院的廊柱漆色斑驳，阶前的桂树开着米粒大的花。",
    "窑厂的烟囱冒着灰烟，晾坯场上砖坯一排一排。",
    "盐田里一格一格的卤水，映着白晃晃的天。",
    "驿道两边是黄了的草，官道上的车辙一道叠着一道。",
    "石桥的栏板上蹲着石狮，狮子脸被摸得光滑。",
    "荷塘里荷叶挤着荷叶，水珠滚到叶心，叶一歪就滑进水里。",
    "矿场的天车架立在井口，缆绳垂进黑洞洞的井里。",
    "考棚里一排排号舍，案板上的墨迹深一道浅一道。",
    "营房的旗杆笔直，旗下马桩一个个空着。",
    "塔林里石塔一座挨着一座，塔身上刻着褪色的字。",
]
SCENERY_FILLERS = ["风从那边吹过来，凉凉的，吹一阵，停一阵。",
                   "鸟叫两声，停了，又叫两声，又停了。",
                   "日影慢慢挪过去，挪过一半，又挪回来一点。",
                   "远处还有一层，一层连着一层，望不到头。",
                   "水声细细的，听久了，就只剩水声了。",
                   "尘土浮在光里，浮上来，沉下去，再浮上来。",
                   "影子拖长，缩短，又拖长。",
                   "灰落在肩上，掸掉了，又落一层。",
                   "一切都安安静静，静静的，静得发闷。",
                   "那颜色深深浅浅，深的是深，浅的是浅。",
                   "虫声一丛一丛，这边起，那边落。",
                   "水珠挂在线上，一颗，两颗，亮晶晶的。",
                   "炊烟直直地升，升到半空，被风折弯。",
                   "石阶一级一级，级的级，阶的阶。",
                   "雾贴在半山，不升，也不降。",
                   "灯晕一圈套一圈，光里浮着细小的飞虫。",
                   "云一团一团，飘过来，又飘过去。",
                   "草叶上的露珠映着天光，风一过就簌簌地抖。"]

# 混合型收尾
MIX_TAILS = ["他叹了口气，接着做手上的事。", "谁也没再说话，就都各自忙各自的。",
             "过了半晌，一切还是老样子。", "他抬头看看天，又低下头继续。"]


def gen_diary():
    """流水账型：起床-干活-睡觉的时间线记账文。"""
    m = random.choice(MORNING)
    n = random.choice(NOON)
    e = random.choice(EVENING)
    role = random.choice(ROLES)
    tail = random.choice(DIARY_TAILS)
    return (f"这{role}的一天是：{m}，{n}，{e}。第二日又是{m}，{n}，{e}。"
            f"第三日还是如此，{tail}")


def gen_repetition():
    """重复型：同一动作车轱辘式重复。"""
    a = random.choice(ACTS)
    return (f"他{a}，{a}了一下，又{a}了一下，{a}了很多下，还在{a}。"
            f"{random.choice(REP_PHRASES)}{random.choice(REP_TAILS)}")


def gen_dialogue():
    """空洞对白型：问来问去全是套话的对话。"""
    t = random.choice(QA_TOPICS)
    turns = random.randint(4, 7)          # 问答轮数
    lines = []
    for i in range(turns):
        q = random.choice(QA_Q).format(t=t)
        a = random.choice(QA_A)
        lines.append(f"“{q}”\n“{a}”")
    return "\n".join(lines) + "\n" + random.choice(QA_TAILS)


def gen_scenery():
    """景物堆砌型：场景开头 + 罗列式通用景物句。"""
    parts = [random.choice(SCENES)]
    for _ in range(random.randint(3, 5)):
        parts.append(random.choice(SCENERY_FILLERS))
    return "".join(parts)


def gen_mixed():
    """混合型：景物 + 空洞对白 + 复读动作拼贴。"""
    t = random.choice(QA_TOPICS)
    q = random.choice(QA_Q).format(t=t)
    a = random.choice(QA_A)
    a2 = random.choice(QA_A)
    act = random.choice(ACTS)
    parts = [
        random.choice(SCENERY_FILLERS),
        f"“{q}”\n“{a}”\n“那再等等？”\n“{a2}”",
        f"他{act}了一下，又{act}了一下。",
        random.choice(MIX_TAILS),
    ]
    return "".join(parts)


GENERATORS = [gen_diary, gen_repetition, gen_dialogue, gen_scenery, gen_mixed]


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 600    # 目标总条数
    path = config.DATA_DIR / "ai_negative.csv"
    existing = pd.read_csv(path)
    seen = set(existing["text"])                               # 用于查重
    print(f"已有负面样本 {len(existing)} 条，目标 {target} 条")

    new_texts = []
    attempts = 0
    while len(new_texts) < target - len(existing) and attempts < 20000:
        attempts += 1
        gen = random.choice(GENERATORS)
        text = gen().strip()
        if text in seen or len(text) < 60 or len(text) > 500:  # 长度与去重过滤
            continue
        seen.add(text)
        new_texts.append(text)

    merged = pd.concat([existing, pd.DataFrame({"label": 0, "text": new_texts})],
                       ignore_index=True)
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)  # 打乱
    merged.to_csv(path, index=False, encoding="utf-8")
    print(f"本轮新增 {len(new_texts)} 条，总计 {len(merged)} 条，已打乱保存到 {path}")
    print(f"长度: 平均 {int(merged['text'].str.len().mean())} 字，"
          f"最短 {merged['text'].str.len().min()}，最长 {merged['text'].str.len().max()}")


if __name__ == "__main__":
    main()
