#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv11 增强训练脚本 - 更长时间、更多数据增强
"""

from ultralytics import YOLO
import torch
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logger.info('=' * 60)
    logger.info('YOLOv11 增强训练开始')
    logger.info('=' * 60)
    
    # 加载之前训练的最佳模型，继续微调
    model = YOLO('runs/detect/train7/weights/best.pt')
    
    # 进行增强训练
    results = model.train(
        data='data.yaml',
        epochs=100,              # 增加到100个epoch
        batch=2,
        imgsz=640,
        device='cpu',
        workers=0,
        patience=50,
        project='runs/detect',
        name='train_enhanced',
        resume=False,            # 从头继续训练
        amp=True,                # 自动混合精度
        save=True,
        exist_ok=False,
        # 数据增强参数
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,              # 旋转10度
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.5,              # 垂直翻转概率
        fliplr=0.5,              # 水平翻转概率
        bgr=0.0,
        mosaic=1.0,              # 马赛克增强
        mixup=0.1,               # Mixup增强
        copy_paste=0.0,
        erasing=0.4,             # 随机擦除
        crop_fraction=1.0,
        verbose=True,
        seed=0,
    )
    
    logger.info('=' * 60)
    logger.info('✓ 增强训练完成！')
    logger.info('=' * 60)
    logger.info(f'结果保存在: runs/detect/train_enhanced')
