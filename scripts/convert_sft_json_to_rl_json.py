import json
import os


def convert_data_format(input_file, output_file):
  """将原始训练集 JSON 文件转换为目标格式。

  :param input_file: 原始 JSON 文件路径
  :param output_file: 转换后的新 JSON 文件路径
  """
  print(f'正在读取原始文件: {input_file} ...')
  if not os.path.exists(input_file):
    print(f'错误: 找不到文件 {input_file}')
    return

  with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

  print(f'成功读取 {len(data)} 个样本，开始转换...')

  converted_data = []
  for item in data:
    # 1. 提取 label 并转换为字符串列表形式，如 "[1, 3]"
    label = item.get('label', [])
    answer_str = f'<answer>{label}</answer>'

    # 2. 提取 images 并对应到新格式的 image 字段
    images = item.get('images', [])

    # 3. 提取 messages 中的第一个 role 为 user 的 content 作为 prompt
    prompt_str = ''
    messages = item.get('messages', [])
    for msg in messages:
      if msg.get('role') == 'user':
        prompt_str = msg.get('content', '')
        break

    # 4. 组装成新格式的字典
    new_item = {'answer': answer_str, 'image': images, 'prompt': prompt_str}
    converted_data.append(new_item)

  # 确保输出目录存在
  output_dir = os.path.dirname(output_file)
  if output_dir and not os.path.exists(output_dir):
    os.makedirs(output_dir)

  # 保存转换后的数据
  print(f'正在保存转换后的数据到: {output_file} ...')
  with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(converted_data, f, ensure_ascii=False, indent=2)

  print('转换完成！')


if __name__ == '__main__':
  # 配置你的输入文件路径和输出文件路径
  INPUT_FILE = 'EasyR1/data/prideMM/sft/remained_train.json'  # 替换为你的原文件路径
  OUTPUT_FILE = (
      'EasyR1/data/prideMM/train_rl_updated.json'  # 替换为你想要的新文件路径
  )

  # 运行转换函数
  convert_data_format(INPUT_FILE, OUTPUT_FILE)