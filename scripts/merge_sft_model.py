

import torch
import os
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

# 设置 CUDA_VISIBLE_DEVICES 确保只使用一张大显存卡，防止多卡调度混乱
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

BASE_MODEL_PATH = "models/Qwen2.5-VL-7B-Instruct" 
# 指向你的 checkpoint 文件夹
CHECKPOINT_PATH = "checkpoints/checkpoint-516"
# 输出路径（确保该目录为空）
OUTPUT_PATH = "models/Qwen2.5-VL-7B-SFT-Merged"

print("正在初始化合并程序...")

# 【关键配置】
# 1. 显存充足时，直接把整个模型加载到 cuda:0，不要用 auto 乱分
# 2. 必须设置 low_cpu_mem_usage=True，防止 CPU 内存爆掉
model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0", 
    low_cpu_mem_usage=True,
    trust_remote_code=True
)

# 加载 LoRA
model = PeftModel.from_pretrained(model, CHECKPOINT_PATH)

# 合并
print("正在合并权重...")
model = model.merge_and_unload()

# 保存
print("正在保存...")
model.save_pretrained(OUTPUT_PATH, safe_serialization=True)
processor = AutoProcessor.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
processor.save_pretrained(OUTPUT_PATH)

print("✅ 合并完成！")