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


def _preprocess_like_mnist(image_path, debug_save_path=None):
    """
    把任意一张图片处理成和 MNIST 训练数据"长得像"的 28x28 灰度图。

    直接 Resize((28,28)) 有个问题：如果原图里数字只占画面中间一小块（比如你截图里
    那种四周留白很多的图标风格数字），直接缩放会让数字本身显得特别小、边缘特别细，
    和 MNIST 里"数字几乎占满 20x20 区域、笔画较粗"的分布完全不一样，模型自然认不出来。

    这里改用 MNIST 官方预处理的思路：
        1. 转灰度，找到背景色（用四个角的平均亮度判断背景是黑是白）
        2. 如果背景是白色，整体反色，变成"黑底白字"
        3. 二值化找到数字的前景像素，裁出最小外接矩形（去掉大片空白背景）
        4. 按长边缩放到 20x20 以内（保持宽高比，不拉伸变形）
        5. 粘贴到 28x28 黑色画布正中间
    这样不管原图里数字占比多大、偏在哪个角落，最终都会变成"数字居中、占满大部分画布"
    的标准形态，和训练数据分布更接近。
    """
    from PIL import Image
    import numpy as np

    img = Image.open(image_path).convert("L")  # 灰度化
    arr = np.array(img, dtype=np.float32)

    # 用四个角的平均亮度判断背景色，比"整张图求平均"更抗干扰
    h, w = arr.shape
    corner = max(2, min(h, w) // 20)
    corners = np.concatenate([
        arr[:corner, :corner].ravel(), arr[:corner, -corner:].ravel(),
        arr[-corner:, :corner].ravel(), arr[-corner:, -corner:].ravel(),
    ])
    background_is_light = corners.mean() > 127

    if background_is_light:
        arr = 255.0 - arr  # 反色，统一成"黑底白字"

    # 二值化找前景（数字笔画）像素，阈值取"背景亮度 + 一点余量"
    threshold = 40.0
    mask = arr > threshold
    ys, xs = np.where(mask)

    if len(xs) == 0:
        # 极端情况：没找到前景像素，直接退回简单缩放，避免程序崩溃
        canvas = np.array(Image.fromarray(arr.astype(np.uint8)).resize((28, 28)), dtype=np.float32)
    else:
        # 裁出数字的最小外接矩形（留 10% 边距，避免笔画贴边被截断）
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        pad_x = max(1, int((x1 - x0) * 0.1))
        pad_y = max(1, int((y1 - y0) * 0.1))
        x0, x1 = max(0, x0 - pad_x), min(w, x1 + pad_x + 1)
        y0, y1 = max(0, y0 - pad_y), min(h, y1 + pad_y + 1)
        digit = arr[y0:y1, x0:x1]

        # 按长边缩放到 20x20 以内，保持宽高比
        dh, dw = digit.shape
        scale = 20.0 / max(dh, dw)
        new_h, new_w = max(1, round(dh * scale)), max(1, round(dw * scale))
        digit_img = Image.fromarray(digit.astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)

        # 粘贴到 28x28 黑色画布正中间
        canvas_img = Image.new("L", (28, 28), color=0)
        offset = ((28 - new_w) // 2, (28 - new_h) // 2)
        canvas_img.paste(digit_img, offset)
        canvas = np.array(canvas_img, dtype=np.float32)

    if debug_save_path:
        Image.fromarray(canvas.astype(np.uint8)).save(debug_save_path)

    tensor = torch.from_numpy(canvas / 255.0).unsqueeze(0)  # (1, 28, 28)
    tensor = (tensor - 0.1307) / 0.3081  # 和训练时同样的归一化
    return tensor.unsqueeze(0)  # (1, 1, 28, 28)


def predict_image(model, image_path, save_debug_image=True):
    """
    对单张图片做预测。会自动：转灰度 -> 判断并统一背景色 -> 裁出数字主体 -> 居中缩放到 28x28。

    注意局限性：这套预处理能较好地适配"手写数字照片/截图"（笔画简单、无渐变阴影），
    但模型本身只在 MNIST 手写数字上训练过，如果输入是印刷体艺术字、logo 风格数字
    （比如带 3D 立体效果、渐变、投影的图标），即使裁剪居中做得再好，图案本身的风格
    和训练数据差异也会很大，预测可能不准——这是训练数据分布的局限，不是预处理的 bug。
    想识别这类图片风格的数字，需要用对应风格的数据重新训练或做数据增强。
    """
    debug_path = None
    if save_debug_image:
        debug_path = os.path.splitext(image_path)[0] + "_debug28x28.png"

    tensor = _preprocess_like_mnist(image_path, debug_save_path=debug_path).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred = probs.argmax().item()

    print(f"预测结果: {pred}  (置信度 {probs[pred].item() * 100:.1f}%)")
    print("各数字概率:")
    for digit, p in enumerate(probs.tolist()):
        print(f"  {digit}: {p * 100:5.1f}%")
    if debug_path:
        print(f"（已保存预处理后的 28x28 图片到 {debug_path}，可以打开看看模型实际“看到”的样子）")
    if probs[pred].item() < 0.5:
        print("提示：置信度偏低，如果原图是艺术字/图标风格的数字（而不是手写笔迹），"
              "模型可能因为没见过这种风格而判断不准，这是正常现象。")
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
