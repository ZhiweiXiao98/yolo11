# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
YOLOv11 训练脚本 - RSNA 肺炎检测数据集
"""

from ultralytics import YOLO
import torch
import argparse
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def train(
    model='yolo11.yaml',           # 模型文件：yolov11n.pt（纳米）、yolo11.yaml（配置文件）
    data='data.yaml',              # 数据集配置文件路径
    epochs=100,                      # 训练轮次，默认100，根据收敛情况调整
    batch=4,                       # 一次性送入的图片数量，如果OOM则改为8
    imgsz=640,                     # 输入图像大小，必须是32的倍数
    device='0',                    # 设备选择：GPU使用0/1/2/3；CPU使用'cpu'
    workers=0,                     # 数据加载线程数，Windows建议设为0避免报错
    patience=50,                   # 早停轮次，如果50轮没有改进则停止
    project='runs/detect',         # 结果保存项目文件夹
    name='train',                  # 实验名称
    resume=False,                  # 是否从断点继续训练
    save_period=-1,                # 每x个epoch保存一次（-1为禁用）
    close_mosaic=10,               # 最后10个epoch关闭马赛克增强
    cache=False,                   # 是否缓存数据集
    verbose=True,                  # 是否输出详细信息
    seed=0,                        # 随机种子
):
    """
    YOLOv11 模型训练函数
    
    参数说明：
    - model: 表示训练的模型结构
    - data: 数据集配置文件路径
    - epochs: 训练轮次，默认100次，只要模型能收敛即可
    - batch: 一次性送多少张图片，太大会报OOM错误
    - imgsz: 输入图像大小，要求32的整数倍，尽量与原始图像保持一致
    - device: 指定训练设备（GPU/CPU）
    - workers: 数据加载时cpu使用的线程数，Windows上建议为0
    """
    
    logger.info('=' * 60)
    logger.info('YOLOv11 训练开始')
    logger.info('=' * 60)
    logger.info(f'模型: {model}')
    logger.info(f'数据集: {data}')
    logger.info(f'轮次: {epochs}')
    logger.info(f'批大小: {batch}')
    logger.info(f'图像大小: {imgsz}')
    logger.info(f'设备: {device}')
    logger.info(f'数据加载线程: {workers}')
    logger.info('=' * 60)
    
    # 检查CUDA可用性
    if device != 'cpu':
        if torch.cuda.is_available():
            logger.info(f'✓ CUDA 可用，检测到 {torch.cuda.device_count()} 个 GPU')
            logger.info(f'  GPU型号: {torch.cuda.get_device_name(0)}')
        else:
            logger.warning('⚠ CUDA 不可用，将使用 CPU 训练')
            device = 'cpu'
    
    # 加载模型
    logger.info(f'加载模型: {model}')
    model = YOLO(model)
    
    # 训练模型
    logger.info('开始训练...')
    results = model.train(
        data=data,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        patience=patience,
        project=project,
        name=name,
        resume=resume,
        save_period=save_period,
        close_mosaic=close_mosaic,
        cache=cache,
        verbose=verbose,
        seed=seed,
        amp=True,                   # 自动混合精度，加快训练
        save=True,                  # 保存检查点
        exist_ok=False,             # 不覆盖现有实验
    )
    
    logger.info('=' * 60)
    logger.info('✓ 训练完成！')
    logger.info('=' * 60)
    logger.info(f'结果保存在: {project}/{name}')
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLOv11 训练脚本')
    parser.add_argument('--model', type=str, default='yolo11.yaml', help='模型文件路径')
    parser.add_argument('--data', type=str, default='data.yaml', help='数据集配置文件')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮次')
    parser.add_argument('--batch', type=int, default=4, help='批大小')
    parser.add_argument('--imgsz', type=int, default=640, help='输入图像大小')
    parser.add_argument('--device', type=str, default='0', help='设备（0/1/2/3/cpu）')
    parser.add_argument('--workers', type=int, default=0, help='数据加载线程数')
    parser.add_argument('--patience', type=int, default=50, help='早停轮次')
    parser.add_argument('--project', type=str, default='runs/detect', help='项目文件夹')
    parser.add_argument('--name', type=str, default='train', help='实验名称')
    parser.add_argument('--resume', action='store_true', help='从断点继续训练')
    parser.add_argument('--epochs-before-close-mosaic', type=int, default=10, help='关闭马赛克的epoch数')
    parser.add_argument('--cache', action='store_true', help='缓存数据集')
    parser.add_argument('--verbose', action='store_true', default=True, help='详细输出')
    
    args = parser.parse_args()
    
    # 执行训练
    train(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume,
        close_mosaic=args.epochs_before_close_mosaic,
        cache=args.cache,
        verbose=args.verbose,
    )
