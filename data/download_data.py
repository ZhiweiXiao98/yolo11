import os
import json
import shutil
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import numpy as np
from io import BytesIO

# 配置
DATASET_NAME = "rafaelpadilla/coco2017"
OUTPUT_DIR = Path(__file__).parent
IMAGES_DIR = OUTPUT_DIR / "images"
LABELS_DIR = OUTPUT_DIR / "labels"
TRAIN_IMAGES = IMAGES_DIR / "train"
TRAIN_LABELS = LABELS_DIR / "train"
VAL_IMAGES = IMAGES_DIR / "val"
VAL_LABELS = LABELS_DIR / "val"
TEST_IMAGES = IMAGES_DIR / "test"
TEST_LABELS = LABELS_DIR / "test"

# 数据集大小限制
MAX_SAMPLES = 100  # 只下载100张图像
TRAIN_RATIO = 0.7  # 70% 用于训练
VAL_RATIO = 0.2    # 20% 用于验证
TEST_RATIO = 0.1   # 10% 用于测试

# COCO 类别（80类）
COCO_CLASSES = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane',
    6: 'bus', 7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light',
    11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench',
    16: 'cat', 17: 'dog', 18: 'horse', 19: 'sheep', 20: 'cow',
    21: 'elephant', 22: 'bear', 23: 'zebra', 24: 'giraffe', 25: 'backpack',
    26: 'umbrella', 27: 'handbag', 28: 'tie', 29: 'suitcase', 30: 'frisbee',
    31: 'skis', 32: 'snowboard', 33: 'sports ball', 34: 'kite', 35: 'baseball bat',
    36: 'baseball glove', 37: 'skateboard', 38: 'surfboard', 39: 'tennis racket',
    40: 'bottle', 41: 'wine glass', 42: 'cup', 43: 'fork', 44: 'knife',
    45: 'spoon', 46: 'bowl', 47: 'banana', 48: 'apple', 49: 'sandwich',
    50: 'orange', 51: 'broccoli', 52: 'carrot', 53: 'hot dog', 54: 'pizza',
    55: 'donut', 56: 'cake', 57: 'chair', 58: 'couch', 59: 'potted plant',
    60: 'bed', 61: 'dining table', 62: 'toilet', 63: 'tv', 64: 'laptop',
    65: 'mouse', 66: 'remote', 67: 'keyboard', 68: 'microwave', 69: 'oven',
    70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
    75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush', 80: 'background'
}

# 反向映射：COCO ID -> 类别索引（0-79）
COCO_ID_TO_CLASS = {coco_id: idx for idx, coco_id in enumerate(sorted(COCO_CLASSES.keys()))}

def create_directories():
    """创建必要的目录"""
    for dir_path in [TRAIN_IMAGES, TRAIN_LABELS, VAL_IMAGES, VAL_LABELS, TEST_IMAGES, TEST_LABELS]:
        dir_path.mkdir(parents=True, exist_ok=True)
    print("✅ 目录结构已创建（train/val/test）")

def download_dataset():
    """从Hugging Face下载COCO2017数据集"""
    print(f"📥 开始下载数据集: {DATASET_NAME}")
    print("   (首次下载可能需要几分钟...)")
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"\n   尝试 {attempt + 1}/{max_retries}...")
            ds = load_dataset(
                DATASET_NAME,
                trust_remote_code=True,
                download_mode='reuse_dataset_if_exists'
            )
            return ds
        except Exception as e:
            if attempt < max_retries - 1:
                import time
                wait_time = (attempt + 1) * 10
                print(f"   ❌ 下载失败: {str(e)[:100]}")
                print(f"   ⏳ 等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                print(f"   ❌ 达到最大重试次数，下载失败")
                raise

def explore_sample(sample):
    """探索样本结构并打印信息"""
    print("\n📋 数据集样本字段:")
    for key in sample.keys():
        value = sample[key]
        if isinstance(value, Image.Image):
            print(f"   ✓ {key}: Image ({value.size})")
        elif isinstance(value, dict):
            print(f"   ✓ {key}: dict ({list(value.keys())[:5]}...)")
        elif isinstance(value, list):
            print(f"   ✓ {key}: list (长度={len(value)})")
            if len(value) > 0 and isinstance(value[0], dict):
                print(f"      样本: {list(value[0].keys())}")
        else:
            print(f"   ✓ {key}: {type(value).__name__}")
    return sample

def convert_coco_to_yolo(bbox, img_width, img_height):
    """
    将COCO bbox格式转换为YOLO格式
    COCO格式: [x_min, y_min, width, height]
    YOLO格式: (x_center, y_center, width, height) - 归一化到0-1
    """
    try:
        x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        
        # 转换为中心坐标
        x_center = (x + w / 2) / img_width
        y_center = (y + h / 2) / img_height
        width = w / img_width
        height = h / img_height
        
        # 确保在0-1范围内
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        return (x_center, y_center, width, height)
    except:
        return None

def convert_to_yolo_format(dataset):
    """
    将COCO数据集转换为YOLO格式
    按照 7:2:1 比例划分为 train/val/test
    """
    print("\n🔄 转换数据为YOLO格式...")
    print(f"   限制样本数: {MAX_SAMPLES}")
    print(f"   划分比例: train={TRAIN_RATIO*100:.0f}% | val={VAL_RATIO*100:.0f}% | test={TEST_RATIO*100:.0f}%")
    
    # 获取第一个样本来探索结构
    for split_name in dataset.keys():
        if len(dataset[split_name]) > 0:
            print(f"\n📊 探索 '{split_name}' 分割的数据结构...")
            first_sample = dataset[split_name][0]
            explore_sample(first_sample)
            break
    
    # 处理训练集
    if 'train' in dataset:
        train_data = dataset['train']
        # 限制数据量
        train_data = train_data.select(range(min(MAX_SAMPLES, len(train_data))))
        process_split_with_division(train_data, 'train')

def process_split_with_division(data, split_name):
    """处理数据集并按照7:2:1比例划分"""
    print(f"\n📊 处理 {split_name} 集并划分... (共 {len(data)} 张图像)")
    
    total = len(data)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)
    
    train_count = 0
    val_count = 0
    test_count = 0
    
    for idx, sample in enumerate(data):
        try:
            # 获取图像
            image = None
            if 'image' in sample:
                img_data = sample['image']
                if isinstance(img_data, Image.Image):
                    image = img_data
                elif isinstance(img_data, dict):
                    if 'bytes' in img_data:
                        image = Image.open(BytesIO(img_data['bytes']))
                    elif 'path' in img_data:
                        image = Image.open(img_data['path'])
                elif isinstance(img_data, np.ndarray):
                    image = Image.fromarray(img_data)
            
            if image is None:
                print(f"   ⚠️  样本 {idx}: 无法解析图像")
                continue
            
            img_width, img_height = image.size
            
            # 判断分配到哪个集合
            if idx < train_end:
                images_dir = TRAIN_IMAGES
                labels_dir = TRAIN_LABELS
                split = 'train'
                train_count += 1
            elif idx < val_end:
                images_dir = VAL_IMAGES
                labels_dir = VAL_LABELS
                split = 'val'
                val_count += 1
            else:
                images_dir = TEST_IMAGES
                labels_dir = TEST_LABELS
                split = 'test'
                test_count += 1
            
            # 保存图像
            image_filename = f"{split}_{idx:06d}.jpg"
            image_path = images_dir / image_filename
            image.save(image_path, quality=95)
            
            # 获取标注信息
            label_filename = f"{split}_{idx:06d}.txt"
            label_path = labels_dir / label_filename
            
            # 处理bboxes
            annotations = None
            bbox_field = None
            
            for field in ['objects', 'annotations', 'bboxes', 'boxes']:
                if field in sample and sample[field] is not None:
                    annotations = sample[field]
                    bbox_field = field
                    break
            
            # 保存标注
            with open(label_path, 'w') as f:
                if annotations is not None:
                    if isinstance(annotations, list) and len(annotations) > 0:
                        for obj in annotations:
                            try:
                                # 获取bbox
                                bbox = None
                                class_id = 0
                                
                                if isinstance(obj, dict):
                                    # 从字典中获取bbox
                                    if 'bbox' in obj:
                                        bbox = obj['bbox']
                                    elif 'box' in obj:
                                        bbox = obj['box']
                                    
                                    # 获取类别ID
                                    if 'category_id' in obj:
                                        coco_id = obj['category_id']
                                        # 映射到YOLO类别（0-79）
                                        if coco_id in COCO_ID_TO_CLASS:
                                            class_id = COCO_ID_TO_CLASS[coco_id]
                                
                                if bbox is not None:
                                    yolo_bbox = convert_coco_to_yolo(bbox, img_width, img_height)
                                    if yolo_bbox:
                                        x_c, y_c, w_norm, h_norm = yolo_bbox
                                        f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w_norm:.6f} {h_norm:.6f}\n")
                            except Exception as e:
                                continue
            
            if (idx + 1) % 20 == 0:
                print(f"   ✓ 已处理 {idx + 1}/{total} 张 | train: {train_count} | val: {val_count} | test: {test_count}")
        
        except Exception as e:
            print(f"   ❌ 样本 {idx} 处理失败: {str(e)[:100]}")
            continue
    
    print(f"✅ 划分完成!")
    print(f"   训练集: {train_count} 张 ({TRAIN_RATIO*100:.0f}%)")
    print(f"   验证集: {val_count} 张 ({VAL_RATIO*100:.0f}%)")
    print(f"   测试集: {test_count} 张 ({TEST_RATIO*100:.0f}%)")

def create_dataset_yaml():
    """创建YOLO格式的data.yaml配置文件"""
    # 获取前5个类别作为示例
    class_names = [COCO_CLASSES[coco_id] for coco_id in sorted(COCO_CLASSES.keys())[:10]]
    
    yaml_content = f"""path: {OUTPUT_DIR.absolute()}
train: images/train
val: images/val
test: images/test

nc: 80  # COCO数据集有80个类别
names: {str(list(COCO_CLASSES.values()))}
"""
    
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"\n✅ 数据配置文件已创建: {yaml_path}")

def main():
    """主函数"""
    print("=" * 70)
    print("🚀 YOLOv11 COCO2017 数据集下载器（精简版）")
    print("=" * 70)
    
    # 1. 创建目录
    create_directories()
    
    # 2. 下载数据集
    dataset = download_dataset()
    print(f"✅ 数据集下载完成!")
    print(f"   数据集分割: {list(dataset.keys())}")
    
    # 3. 转换为YOLO格式
    convert_to_yolo_format(dataset)
    
    # 4. 创建data.yaml
    create_dataset_yaml()
    
    print("\n" + "=" * 70)
    print("🎉 数据准备完成!")
    print(f"📁 数据位置:")
    print(f"   - 训练集: {TRAIN_IMAGES} ({int(MAX_SAMPLES * TRAIN_RATIO)} 张)")
    print(f"   - 验证集: {VAL_IMAGES} ({int(MAX_SAMPLES * VAL_RATIO)} 张)")
    print(f"   - 测试集: {TEST_IMAGES} ({int(MAX_SAMPLES * TEST_RATIO)} 张)")
    print(f"   - 配置文件: {OUTPUT_DIR / 'data.yaml'}")
    print("\n📚 下一步: 使用以下代码开始训练:")
    print("   from ultralytics import YOLO")
    print("   model = YOLO('yolov11n.pt')")
    print("   results = model.train(data='data/data.yaml', epochs=100, imgsz=640, device=0)")
    print("=" * 70)

if __name__ == "__main__":
    main()
