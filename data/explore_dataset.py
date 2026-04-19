"""探索Hugging Face数据集结构"""
import json
from datasets import load_dataset

print("=" * 70)
print("📊 探索 license-plate-detection 数据集结构")
print("=" * 70)

# 加载数据集
print("\n📥 正在加载数据集... (首次加载会下载数据，可能需要一会儿)")
ds = load_dataset("UniDataPro/license-plate-detection")

# 显示数据集基本信息
print("\n✅ 数据集加载完成!")
print(f"\n📋 数据集分割: {list(ds.keys())}")

for split in ds.keys():
    print(f"   - {split}: {len(ds[split])} 个样本")

# 显示第一个样本的结构
print("\n" + "=" * 70)
first_split = list(ds.keys())[0]
print(f"📝 第一个分割 '{first_split}' 的样本结构:")
print("=" * 70)

first_sample = ds[first_split][0]
print(f"\n样本字段: {list(first_sample.keys())}\n")

# 逐个显示字段信息
for key, value in first_sample.items():
    if isinstance(value, dict):
        print(f"【{key}】(dict):")
        for k, v in value.items():
            if isinstance(v, (list, tuple)):
                print(f"  └─ {k}: {type(v).__name__} (长度: {len(v)})")
                if len(v) > 0:
                    print(f"     样本: {v[:2] if isinstance(v, (list, tuple)) else str(v)[:100]}")
            else:
                print(f"  └─ {k}: {type(v).__name__} = {str(v)[:100]}")
    elif isinstance(value, (list, tuple)):
        print(f"【{key}】(list/tuple, 长度: {len(value)}):")
        if len(value) > 0 and isinstance(value[0], dict):
            print(f"  └─ 包含 {len(value)} 个字典对象")
            print(f"     样本: {value[0]}")
        else:
            print(f"  └─ 内容: {str(value)[:150]}")
    else:
        print(f"【{key}】({type(value).__name__}): {str(value)[:150]}")

# 显示更多样本的预览
print("\n" + "=" * 70)
print("📸 数据集样本预览:")
print("=" * 70)

for idx in range(min(3, len(ds[first_split]))):
    sample = ds[first_split][idx]
    print(f"\n样本 #{idx}:")
    for key in sample.keys():
        value = sample[key]
        if isinstance(value, dict):
            print(f"  {key}: {list(value.keys())}")
        elif isinstance(value, (list, tuple)):
            print(f"  {key}: 列表 (长度={len(value)})")
        else:
            print(f"  {key}: {str(value)[:80]}")

print("\n" + "=" * 70)
print("✅ 数据集探索完成!")
print("=" * 70)
