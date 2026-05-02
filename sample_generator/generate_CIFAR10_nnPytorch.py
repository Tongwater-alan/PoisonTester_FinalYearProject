# generate_CIFAR10_hookable_pytorch.py
# 【可被 hook 的固定模組 + state_dict 封包】版本
# 執行後會產生：
#   1. cifar10_test_dataset.npz
#   2. trained_cifar10_hookable_model.pt  ← 含 architecture/state_dict 的可重建封包

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import sys
from pathlib import Path
from torch.utils.data import random_split, DataLoader
import torch.optim as optim
from tqdm import tqdm
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from poison_tester_ui.models.simple_cifar10_cnn import (
    ARCHITECTURE_NAME,
    build_model,
)

# ==================== 參數設定 ====================
IMG_H, IMG_W, IMG_C = 32, 32, 3
NUM_CLASSES = 10
VAL_RATIO = 0.1
SEED = 42
EPOCHS = 30
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"使用裝置：{DEVICE}")

# ==================== 主程式 ====================
if __name__ == "__main__":
    mp.freeze_support()

    # 1. 下載並處理 CIFAR-10
    print("正在下載並處理真實 CIFAR-10 資料集...")
    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    val_size = int(len(train_dataset) * VAL_RATIO)
    train_size = len(train_dataset) - val_size
    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], generator=generator
    )

    def dataset_to_nchw(dataset):
        x_list, y_list = [], []
        for img, label in dataset:
            x_list.append(img.numpy())
            y_list.append(label)
        x = np.stack(x_list, axis=0).astype(np.float32)
        y = np.array(y_list, dtype=np.int64)
        return x, y

    print("正在轉換資料集...")
    x_train, y_train = dataset_to_nchw(train_subset)
    x_val, y_val = dataset_to_nchw(val_subset)
    x_test, y_test = dataset_to_nchw(test_dataset)

    np.savez(
        "cifar10_test_dataset.npz",
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
        schema_used="cifar10_nchw",
        format="NCHW",
        num_classes=NUM_CLASSES
    )
    print(f"✅ 資料集已產生：cifar10_test_dataset.npz")
    print(f"   - train: {x_train.shape} | val: {x_val.shape} | test: {x_test.shape}")

    # 2. 建立標準 nn.Module（層名清晰，可被 hook）
    model = build_model(num_classes=NUM_CLASSES).to(DEVICE)

    # 3. 訓練模型
    print(f"開始訓練模型（{EPOCHS} 個 epoch）...")
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(loss=running_loss/len(train_loader), acc=100.*correct/total)

        print(f"Epoch {epoch+1} 完成 - Loss: {running_loss/len(train_loader):.4f} | Accuracy: {100.*correct/total:.2f}%")

    print("✅ 模型訓練完成！")

    # 4. 儲存成「可被 hook 的一般 nn.Module」（最重要部分）
    model = model.cpu()
    torch.save(
        {
            "format": "state_dict_package",
            "architecture": ARCHITECTURE_NAME,
            "num_classes": NUM_CLASSES,
            "state_dict": model.state_dict(),
        },
        "trained_cifar10_hookable_model.pt",
    )
    torch.save(model.state_dict(), "trained_cifar10_hookable_state_dict.pth")  # 額外備份

    # 顯示可被 hook 的層名稱（供您在 UI 中選擇 feature_layer）
    print("\n📋 可被 hook 的層名稱（feature_layer 可選）：")
    for name, module in model.named_modules():
        if len(name) > 0:  # 跳過 root
            print(f"   • {name}  →  {type(module).__name__}")

    print("\n✅ 已產生可被 hook 的模型：trained_cifar10_hookable_model.pt")
    print("   - 這是 state_dict 封包（由固定模組重建為 nn.Module）")
    print("   - 載入後可直接使用 register_forward_hook")
    print("   - UI 中的「PyTorch feature_layer」下拉選單會出現上面列出的層名")

    print("\n🎉 完成！")
    print("請上傳到 Poison Tester UI：")
    print("   • 資料集 → cifar10_test_dataset.npz")
    print("   • 模型 → trained_cifar10_hookable_model.pt")
    print("現在執行 PyTorch 流程時，Feature Collision / Hidden Trigger 等攻擊就能正常 hook 了！")