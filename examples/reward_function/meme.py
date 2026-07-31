# # Copyright 2024 Bytedance Ltd. and/or its affiliates
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.

# """
# Meme Hate Detection Reward Function

# 奖励函数用于模因仇恨检测任务
# 输出格式要求：<thinking>推理过程</thinking><answer>答案</answer>
# 答案可能是单个类别或列表，如：[0, -1]

# 评分规则：
# - format_reward: 完全匹配<thinking></thinking><answer></answer>格式才给分（1.0）
# - accuracy_reward: 检查提取的答案是否正确（1.0）
# - total_reward = accuracy_reward + 0.1 × format_reward
# """

# import re
# import json
# from typing import Any


# # Metadata
# REWARD_NAME = "meme_hate_detection"
# REWARD_TYPE = "batch"


# def extract_answer(response: str) -> str:
#     """
#     从<answer>标签中提取答案

#     Args:
#         response: 模型生成的响应文本

#     Returns:
#         提取的答案（去除空格），如果未找到则返回空字符串
#     """
#     pattern = r'<answer>\s*(.*?)\s*</answer>'
#     match = re.search(pattern, response, re.DOTALL)
#     if match:
#         return match.group(1).strip()
#     return ""


# def extract_ground_truth(ground_truth: str) -> str:
#     """
#     从ground_truth中提取答案

#     Args:
#         ground_truth: ground truth文本，格式如 "<answer>[0, -1]</answer>" 或 "[0, -1]"

#     Returns:
#         提取的答案
#     """
#     # 如果包含<answer>标签，提取其中的内容
#     if '<answer>' in ground_truth:
#         pattern = r'<answer>\s*(.*?)\s*</answer>'
#         match = re.search(pattern, ground_truth, re.DOTALL)
#         if match:
#             return match.group(1).strip()

#     # 否则直接返回去除空格的内容
#     return ground_truth.strip()


# def normalize_answer(answer: str) -> str:
#     """
#     标准化答案格式用于比较

#     Args:
#         answer: 提取的答案字符串

#     Returns:
#         标准化后的答案字符串
#     """
#     # 去除空格
#     answer = answer.strip()

#     # 尝试解析为JSON（如果是列表格式）
#     try:
#         # 尝试解析JSON列表
#         parsed = json.loads(answer)
#         # 如果是列表，转换为标准格式的字符串
#         if isinstance(parsed, list):
#             # 对列表元素排序（确保顺序一致）
#             parsed_sorted = sorted(parsed)
#             return json.dumps(parsed_sorted, separators=(',', ':'))
#         # 如果是单个值，返回字符串形式
#         return str(parsed)
#     except (json.JSONDecodeError, ValueError):
#         # 如果不是JSON格式，直接返回去除空格的字符串
#         # 处理可能的格式变体：[0, -1] -> [0,-1]
#         answer = re.sub(r'\s+', '', answer)
#         return answer


# def format_reward(response: str) -> float:
#     """
#     格式奖励：必须完全匹配<thinking></thinking><answer></answer>才给分

#     Args:
#         response: 模型生成的响应文本

#     Returns:
#         格式奖励分数（1.0或0.0）
#     """
#     # 使用一个正则表达式同时检查两个标签的完整性
#     pattern = r'<thinking>.*?</thinking>.*?<answer>.*?</answer>'
#     return 1.0 if re.search(pattern, response, re.DOTALL) else 0.0


# def accuracy_reward(response: str, ground_truth: str) -> float:
#     """
#     准确性奖励：检查答案是否正确

#     Args:
#         response: 模型生成的响应文本
#         ground_truth: 正确答案

#     Returns:
#         准确性奖励分数（1.0或0.0）
#     """
#     # 从响应中提取答案
#     extracted_answer = extract_answer(response)

#     # 从ground_truth中提取正确答案
#     correct_answer = extract_ground_truth(ground_truth)

#     # 标准化两个答案进行比较
#     normalized_extracted = normalize_answer(extracted_answer)
#     normalized_correct = normalize_answer(correct_answer)

#     # 直接比较标准化后的答案
#     if normalized_extracted == normalized_correct:
#         return 1.0

#     # 如果标准化后不同，尝试更灵活的匹配
#     # 处理可能的格式差异：[0, -1] vs "Benign" vs "0"
#     try:
#         # 尝试解析为JSON
#         extracted_parsed = json.loads(normalized_extracted) if normalized_extracted.startswith('[') else normalized_extracted
#         correct_parsed = json.loads(normalized_correct) if normalized_correct.startswith('[') else normalized_correct

#         # 如果都是列表，比较内容
#         if isinstance(extracted_parsed, list) and isinstance(correct_parsed, list):
#             if sorted(extracted_parsed) == sorted(correct_parsed):
#                 return 1.0

#         # 如果都是字符串或数字，直接比较
#         if str(extracted_parsed) == str(correct_parsed):
#             return 1.0
#     except (json.JSONDecodeError, ValueError):
#         # JSON解析失败，进行字符串比较
#         if normalized_extracted.lower() == normalized_correct.lower():
#             return 1.0

#     return 0.0


# def compute_score(
#     reward_inputs: list[dict[str, Any]],
#     format_weight: float = 0.1
# ) -> list[dict[str, float]]:
#     """
#     计算综合奖励分数
#     总奖励 = 准确性奖励 + format_weight × 格式奖励

#     Args:
#         reward_inputs: 包含response和ground_truth的输入列表
#         format_weight: 格式奖励权重（默认0.1）

#     Returns:
#         包含各项奖励分数的字典列表
#     """
#     scores = []
#     for reward_input in reward_inputs:
#         # 清理响应文本（处理特殊格式）
#         response = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["response"])

#         # 计算各项奖励
#         format_score = format_reward(response)
#         accuracy_score = accuracy_reward(response, reward_input["ground_truth"])

#         # 总奖励 = 准确性 + 0.1 × 格式
#         overall_score = accuracy_score + format_weight * format_score

#         scores.append({
#             "overall": overall_score,
#             "format": format_score,
#             "accuracy": accuracy_score,
#         })

#     return scores

# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Meme Hate Detection Reward Function

奖励函数用于模因仇恨检测任务
输出格式要求：<thinking>推理过程</thinking><answer>答案</answer>

Ground truth格式：数字列表如 [0, -1] 或 [1, 2]
模型输出格式：单词如 "Benign", "individual", "community" 等

对应关系：
- [0, -1] → "Benign" (无仇恨内容)
- [1, 0] → "undirected" (无特定攻击目标)
- [1, 1] → "individual" (攻击个人)
- [1, 2] → "community" (攻击社群)
- [1, 3] → "organization" (攻击组织)

评分规则：
- format_reward: 完全匹配<thinking></thinking><answer></answer>格式才给分（1.0）
- accuracy_reward: 检查提取的答案是否正确（1.0）
- total_reward = accuracy_reward + 0.1 × format_reward
"""

import re
import json
from typing import Any


# Metadata
REWARD_NAME = "meme_hate_detection"
REWARD_TYPE = "batch"

# 标签映射：数字 → 单词
LABEL_MAP = {
    0: "undirected",    # 无特定攻击目标
    1: "individual",    # 个人
    2: "community",     # 社群
    3: "organization",  # 组织
}


def extract_answer(response: str) -> str:
    """
    从<answer>标签中提取答案

    Args:
        response: 模型生成的响应文本

    Returns:
        提取的答案（去除空格），如果未找到则返回空字符串
    """
    pattern = r'<answer>\s*(.*?)\s*</answer>'
    match = re.search(pattern, response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def convert_numbers_to_word(numbers: list) -> str:
    """
    将数字列表转换为对应的单词

    Args:
        numbers: 数字列表，如 [0, -1] 或 [1, 2]

    Returns:
        对应的单词，如 "Benign" 或 "community"
    """
    # [0, -1] 表示 Benign（无仇恨内容）
    if numbers[0] == 0:
        return "Benign"

    # [1, x] 表示有仇恨内容，第二位数字决定具体类别
    if numbers[0] == 1:
        second_number = numbers[1] if len(numbers) > 1 else -1
        return LABEL_MAP.get(second_number, "unknown")

    # 其他情况返回未知
    return "unknown"


def extract_ground_truth(ground_truth: str) -> str:
    """
    从ground_truth中提取答案

    Args:
        ground_truth: ground truth文本，格式如 "<answer>[0, -1]</answer>" 或 "[0, -1]"

    Returns:
        提取的答案
    """
    # 如果包含<answer>标签，提取其中的内容
    if '<answer>' in ground_truth:
        pattern = r'<answer>\s*(.*?)\s*</answer>'
        match = re.search(pattern, ground_truth, re.DOTALL)
        if match:
            return match.group(1).strip()

    # 否则直接返回去除空格的内容
    return ground_truth.strip()


def normalize_answer(answer: str) -> str:
    """
    标准化答案格式用于比较
    - 如果是数字列表，转换为对应的单词
    - 如果是单词，统一为小写后转回标准格式

    Args:
        answer: 提取的答案字符串

    Returns:
        标准化后的答案字符串（单词形式）
    """
    # 去除空格
    answer = answer.strip()

    # 尝试解析为JSON（如果是列表格式）
    try:
        parsed = json.loads(answer)
        # 如果是列表，转换为对应的单词
        if isinstance(parsed, list):
            return convert_numbers_to_word(parsed)
        # 如果是单个数字或值，返回字符串形式
        return str(parsed)
    except (json.JSONDecodeError, ValueError):
        # 如果不是JSON格式，说明是单词形式
        # 标准化单词：转小写后匹配（支持大小写不敏感）
        answer_lower = answer.lower()

        # 特殊处理：Benign
        if answer_lower == "benign":
            return "Benign"

        # 匹配标签映射中的单词（大小写不敏感）
        for label_word in LABEL_MAP.values():
            if answer_lower == label_word.lower():
                return label_word

        # 如果都不匹配，返回原答案（转小写）
        return answer_lower


def format_reward(response: str) -> float:
    """
    格式奖励：必须完全匹配<thinking></thinking><answer></answer>才给分

    Args:
        response: 模型生成的响应文本

    Returns:
        格式奖励分数（1.0或0.0）
    """
    # 使用一个正则表达式同时检查两个标签的完整性
    pattern = r'<thinking>.*?</thinking>.*?<answer>.*?</answer>'
    return 1.0 if re.search(pattern, response, re.DOTALL) else 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    """
    准确性奖励：检查答案是否正确
    Ground truth是数字列表，模型输出是单词，需要转换后比较

    Args:
        response: 模型生成的响应文本
        ground_truth: 正确答案（数字列表格式）

    Returns:
        准确性奖励分数（1.0或0.0）
    """
    # 从响应中提取答案（模型输出的是单词）
    extracted_answer = extract_answer(response)

    # 从ground_truth中提取正确答案（数字列表）
    correct_answer = extract_ground_truth(ground_truth)

    # 标准化两个答案进行比较
    # - extracted_answer: 单词 → 标准化为单词
    # - correct_answer: 数字列表 → 转换为单词
    normalized_extracted = normalize_answer(extracted_answer)
    normalized_correct = normalize_answer(correct_answer)

    # 直接比较标准化后的单词
    if normalized_extracted == normalized_correct:
        return 1.0

    # 备用：大小写不敏感比较
    if normalized_extracted.lower() == normalized_correct.lower():
        return 1.0

    return 0.0


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1
) -> list[dict[str, float]]:
    """
    计算综合奖励分数
    总奖励 = 准确性奖励 + format_weight × 格式奖励

    Args:
        reward_inputs: 包含response和ground_truth的输入列表
        format_weight: 格式奖励权重（默认0.1）

    Returns:
        包含各项奖励分数的字典列表
    """
    scores = []
    for reward_input in reward_inputs:
        # 清理响应文本（处理特殊格式）
        response = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["response"])

        # 计算各项奖励
        format_score = format_reward(response)
        accuracy_score = accuracy_reward(response, reward_input["ground_truth"])

        # 总奖励 = 准确性 + 0.1 × 格式
        overall_score = accuracy_score + format_weight * format_score

        scores.append({
            "overall": overall_score,
            "format": format_score,
            "accuracy": accuracy_score,
        })

    return scores