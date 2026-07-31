import json
import os


def convert_jsonl_to_target_format(jsonl_path, output_path):
  """将包含模型预测结果的 jsonl 文件转换为目标 JSON 格式。

  :param jsonl_path: 输入的 jsonl 文件路径
  :param output_path: 转换后的输出 JSON 文件路径
  """
  print(f'正在读取 jsonl 文件: {jsonl_path} ...')
  if not os.path.exists(jsonl_path):
    print(f'错误: 找不到文件 {jsonl_path}')
    return

  converted_data = []

  with open(jsonl_path, 'r', encoding='utf-8') as f:
    for line_num, line in enumerate(f, 1):
      line = line.strip()
      if not line:
        continue
      try:
        item = json.loads(line)

        # 1. 提取 img_id 并包装为列表形式
        img_id = item.get('img_id', '')
        image_list = [img_id] if img_id else []

        # 2. 提取 pred_label（这里以 pred_label 为例，如果需要真实的 label 可以改为 item.get('label')）
        pred_label = item.get('pred_label', [])
        answer_str = f'<answer>{pred_label}</answer>'

        # 3. 提取 prompt（从 model_response 或者是如果你有原 prompt 字段，这里默认构造标准的格式）
        # 如果你的 jsonl 里没有单独的 prompt 字段，可以根据需要写死或通过其他方式获取。
        # 这里自动复用你提到的标准 prompt 模板，或者如果你的 jsonl 包含 prompt 也可以直接用 item.get('prompt')
        prompt_str = (
            '<image>\n[meme text]: "..."\n\nBased on the content and context'
            ' of this meme, does this meme express hate or negative bias'
            ' toward any of the following targets?\nundirected、individual、community、organization\nIf'
            ' the meme does not contain any hateful content, respond with'
            ' Benign.'
        )
        if 'prompt' in item:
          prompt_str = item['prompt']

        # 4. 组装成新格式字典
        new_item = {
            'answer': answer_str,
            'image': image_list,
            'prompt': prompt_str,
        }
        converted_data.append(new_item)

      except json.JSONDecodeError as e:
        print(f'解析第 {line_num} 行时出错: {e}')

  print(f'成功转换 {len(converted_data)} 个样本。')

  # 确保输出目录存在
  output_dir = os.path.dirname(output_path)
  if output_dir and not os.path.exists(output_dir):
    os.makedirs(output_dir)

  # 保存为标准的 JSON 文件
  print(f'正在将结果保存至: {output_path} ...')
  with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(converted_data, f, ensure_ascii=False, indent=2)

  print('转换完成！')


if __name__ == '__main__':
  # 路径配置
  JSONL_PATH = 'EasyR1/data/prideMM/sft/train.jsonl'  # 替换为你的 jsonl 路径
  OUTPUT_PATH = 'EasyR1/data/prideMM/train_rl_updated_1.json'  # 替换为你想要保存的 json 路径

  convert_jsonl_to_target_format(JSONL_PATH, OUTPUT_PATH)