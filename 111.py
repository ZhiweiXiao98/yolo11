import torch
from torch.backends import cudnn

print(f"1. CUDA 是否可用: {torch.cuda.is_available()}")
print(f"2. cuDNN 是否可用: {cudnn.is_available()}")
print(f"3. cuDNN 版本号: {cudnn.version()}")
print(f"4. 当前显卡算力: {torch.cuda.get_device_capability(0)}")