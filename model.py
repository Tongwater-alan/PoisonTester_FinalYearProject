import torch
import torch.nn as nn

class SimpleCIFARModel(nn.Module):
    """适用于 CIFAR-10 的简单 CNN 模型（输入: NCHW float32 [0,1]）"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 【平台验证必需】build_model 接口
def build_model(num_classes=10):
    """返回模型实例（平台会调用这个函数）"""
    return SimpleCIFARModel(num_classes=num_classes)

# 使用示例（本地测试用）:
# model = build_model(num_classes=10)
# model.load_state_dict(torch.load('weights.pth', map_location='cpu', weights_only=True))
# model.eval()
