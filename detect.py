import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
 
if __name__ == '__main__':
    # 使用刚刚训练的模型权重
    model = YOLO('runs/detect/train13/weights/best.pt')
    
    # 在测试集上进行预测
    results = model.predict(
        source='datasets/images/test',  # 测试集图像路径
        imgsz=640,
        device='0',  # 使用GPU进行推理
        save=True,     # 保存预测结果
        conf=0.05,     # 降低置信度阈值到0.05以显示所有检测
        iou=0.45,      # IOU阈值
        max_det=300,   # 最大检测数
        project='runs/detect',  # 结果保存项目
        name='detect_results_v4',  # 结果保存文件夹名称
        verbose=True   # 显示详细信息
    )
    
    print("\n✅ 预测完成！")
    print(f"结果已保存到: runs/detect/detect_results_v4")

