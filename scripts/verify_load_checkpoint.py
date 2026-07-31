import torch
from transformers import AutoModelForVision2Seq
from peft import PeftModel

# 路径配置（请根据实际情况修改）
BASE_MODEL_PATH = "models/Qwen3-VL-8B-Instruct"
# 路径指向包含 adapter_config.json 的那个文件夹
ADAPTER_PATH = "checkpoints/prideMM_rl/qwen3_vl_prideMM_grpo_20260706_224619/global_step_19/actor/lora_adapter"

def main():
    print(f"正在加载基座模型: {BASE_MODEL_PATH} ...")
    try:
        # 加载基座模型
        base_model = AutoModelForVision2Seq.from_pretrained(
            BASE_MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        print("基座模型加载成功！")

        print(f"正在加载 LoRA 适配器: {ADAPTER_PATH} ...")
        # 加载 LoRA 权重
        model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        print("LoRA 适配器加载成功！")
        
        print("\n模型加载全流程验证通过！")
        print(f"模型结构: {type(model)}")

    except Exception as e:
        print(f"\n加载失败，错误信息: {e}")

if __name__ == "__main__":
    main()