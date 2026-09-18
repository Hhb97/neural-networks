"""
基于 CNN 的手写数字识别（MNIST，数字 0-9）
========================================

依赖安装：
    pip install torch torchvision --break-system-packages

运行：
    python mnist_cnn.py          # 训练 + 测试 + 保存模型
    python mnist_cnn.py --predict some_digit.png   # 用训练好的模型预测一张图片

设计思路（对应你线性代数/高数笔记里的知识点）：
- 卷积层：本质是"局部感受野 + 权重共享"的矩阵运算，可以理解成用一个小矩阵（卷积核）
  在图像上滑动做"加权求和"，提取边缘、笔画等局部特征。
- 池化层：对局部区域取最大值，压缩尺寸、增强平移不变性。
- 全连接层：和你笔记里 MLP 章节的 W·x + b 完全一样，把卷积提取的特征映射到 10 个类别。
- 损失函数 + 反向传播 + 梯度下降：训练过程就是链式法则算梯度、然后 w = w - lr * grad。
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "mnist_cnn.pt"


class DigitCNN(nn.Module):
    """
    简单的两层卷积 + 两层全连接网络，专门用来识别 28x28 的手写数字（0-9）。

    结构：
        输入 (1, 28, 28)
        -> 卷积1 (32 个 3x3 卷积核) -> ReLU -> 最大池化(2x2)   => (32, 14, 14)
        -> 卷积2 (64 个 3x3 卷积核) -> ReLU -> 最大池化(2x2)   => (64, 7, 7)
        -> 展平成向量 (64*7*7,)
        -> 全连接1 (128) -> ReLU -> Dropout
        -> 全连接2 (10)   => 10 个数字类别的得分（logits）
    """

    def __init__(self):
        super().__init__()
        # 卷积层：padding=1 保证卷积后尺寸不变，交给池化层负责下采样
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # 两次池化后，28x28 -> 14x14 -> 7x7，通道数是 64
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 输出层：10 个数字（0~9）的得分
        self.dropout = nn.Dropout(p=0.25)  # 训练时随机丢弃部分神经元，缓解过拟合

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # (32,28,28) -> (32,14,14)
        x = self.pool(F.relu(self.conv2(x)))   # (64,14,14) -> (64,7,7)
        x = torch.flatten(x, start_dim=1)      # 展平成 (batch, 64*7*7)，对接全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)                        # 不在这里加 softmax，交给损失函数处理
        return x


def get_dataloaders(batch_size=64, data_dir="./data"):
    """下载并加载 MNIST 数据集，返回训练集和测试集的 DataLoader。"""
    # MNIST 官方统计出的均值/标准差，用于归一化，帮助模型更快收敛
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)
    return train_loader, test_loader


def train(model, train_loader, optimizer, epoch):
    """跑一个 epoch 的训练：前向传播 -> 算损失 -> 反向传播 -> 梯度下降更新参数。"""
    model.train()
    total_loss = 0.0
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()                  # 清空上一步残留的梯度
        logits = model(images)                 # 前向传播，得到每个类别的得分
        loss = F.cross_entropy(logits, labels)  # 交叉熵损失（内部包含 softmax）
        loss.backward()                        # 反向传播，自动求出所有参数的梯度
        optimizer.step()                       # 用梯度下降（这里用 Adam）更新参数

        total_loss += loss.item()
        if batch_idx % 200 == 0:
            print(f"  [epoch {epoch}] batch {batch_idx:>4}/{len(train_loader)}  "
                  f"loss={loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    print(f"epoch {epoch} 平均训练损失: {avg_loss:.4f}")


@torch.no_grad()
def evaluate(model, test_loader):
    """在测试集上评估准确率，不计算梯度，节省显存/内存。"""
    model.eval()
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        preds = logits.argmax(dim=1)  # 取得分最高的类别作为预测结果
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    accuracy = correct / total
    print(f"测试集准确率: {accuracy * 100:.2f}%  ({correct}/{total})")
    return accuracy


def predict_image(model, image_path):
    """
    对单张图片做预测。要求图片是手写数字，会自动转成灰度并缩放到 28x28。
    背景建议是黑色、数字是白色（和 MNIST 训练数据一致）；如果你的图片是白底黑字，
    脚本会自动尝试反色处理。
    """
    from PIL import Image

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    img = Image.open(image_path)
    tensor = transform(img)

    # 简单启发式：如果图片整体偏亮（背景是白色），大概率是白底黑字，做一次反色
    if tensor.mean() > 0:
        tensor = -tensor

    tensor = tensor.unsqueeze(0).to(DEVICE)  # 增加 batch 维度: (1, 1, 28, 28)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred = probs.argmax().item()

    print(f"预测结果: {pred}  (置信度 {probs[pred].item() * 100:.1f}%)")
    print("各数字概率:")
    for digit, p in enumerate(probs.tolist()):
        print(f"  {digit}: {p * 100:5.1f}%")
    return pred


def main():
    parser = argparse.ArgumentParser(description="基于 CNN 的手写数字识别（MNIST）")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="批量大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--predict", type=str, default=None,
                         help="传入一张图片路径，用已训练好的模型直接预测，跳过训练")
    args = parser.parse_args()

    model = DigitCNN().to(DEVICE)

    if args.predict:
        # 预测模式：如果本地有已保存的模型就直接加载，没有就先提示需要训练
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            print(f"已加载模型: {MODEL_PATH}")
        else:
            print(f"未找到已训练模型 {MODEL_PATH}，请先不带 --predict 参数运行一次以完成训练。")
            return
        predict_image(model, args.predict)
        return

    # 训练模式
    print(f"使用设备: {DEVICE}")
    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train(model, train_loader, optimizer, epoch)
        acc = evaluate(model, test_loader)
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> 新的最佳准确率，模型已保存到 {MODEL_PATH}")

    print(f"\n训练结束，最佳测试准确率: {best_acc * 100:.2f}%")
    print(f"之后可以用 python mnist_cnn.py --predict 你的图片.png 来做单图预测")


if __name__ == "__main__":
    main()
