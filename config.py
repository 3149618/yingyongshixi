# -*- coding: utf-8 -*-
"""
全局配置模块：集中管理 API 密钥、模型名称和项目路径。
所有模块从这里读取配置，方便统一修改。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（config.py 所在目录）
BASE_DIR = Path(__file__).resolve().parent

# 从项目根目录的 .env 文件读取密钥（不会污染系统环境变量）
load_dotenv(BASE_DIR / ".env")

# ============ 大模型配置（DeepSeek API） ============
# 密钥存放在 .env 文件中，格式：DEEPSEEK_API_KEY=sk-xxxxxx
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-请替换成你的DeepSeek密钥")
BASE_URL = "https://api.deepseek.com"   # DeepSeek 兼容 OpenAI 接口格式
LLM_MODEL = "deepseek-chat"             # 对话模型名称

# ============ 生成参数默认值 ============
DEFAULT_TEMPERATURE = 0.8    # 越大越有创意，越小越稳定
DEFAULT_MAX_TOKENS = 2000    # 单次生成的最大长度

# ============ 小模型联动阈值 ============
SCORE_THRESHOLD = 0.60       # 小模型评分低于该值时触发自动重写
MAX_REWRITE = 1              # 每章最多自动重写次数（防止死循环烧钱）

# ============ 目录路径 ============
DATA_DIR = BASE_DIR / "data"        # 数据集目录
MODEL_DIR = BASE_DIR / "models"     # 训练好的小模型保存目录
OUTPUT_DIR = BASE_DIR / "output"    # 生成的小说作品输出目录
