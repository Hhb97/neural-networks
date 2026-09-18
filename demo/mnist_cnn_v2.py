"""
基于 CNN 的手写数字识别（MNIST，数字 0-9）—— v2 增强版
================================================

和 mnist_cnn.py 的区别：这一版专门针对"识别度太窄"的问题做了增强，
让模型能认出更多写法/角度/粗细不同的数字，而不只是标准 MNIST 风格。

依赖安装：
    pip install torch torchvision --break-system-packages

运行：
    python mnist_cnn_v2.py          # 训练 + 测试 + 保存模型（会保存成 mnist_cnn_v2.pt，不会覆盖 v1）
    python mnist_cnn_v2.py --predict some_digit.png   # 用训练好的模型预测一张图片

三处"放宽识别范围"的改动，对应你之前遇到的问题：
1. 【训练数据更"杂"】给训练图片加了随机旋转、平移、缩放、错切（RandomAffine），
   相当于让模型在训练时就见过"歪一点、斜一点、大一点、小一点"的数字，
   而不是只见过标准 MNIST 里居中端正的写法。这是解决"识别度窄"的根本方法——
   模型没见过的写法，永远认不准，见过的变化越多，泛化范围就越宽。
2. 【网络加了 BatchNorm】数据增强会让每个 batch 内部数值波动变大，加 BatchNorm
   （批归一化）能让每层输入的分布更稳定，训练收敛更快、更不容易学偏。
3. 【预测时做测试时增强 TTA】对同一张输入图片，做几次轻微的随机平移/旋转，
   分别预测再把概率取平均——相当于"多看几眼、多个角度"，比只看一眼更稳。
   同时预处理时加了一点高斯模糊，让裁剪出来的笔画边缘更接近 MNIST 里
   那种自带抗锯齿的灰度笔迹，而不是生硬的二值化边缘。

设计思路（对应你线性代数/高数笔记里的知识点）：
- 卷积层：本质是"局部感受野 + 权重共享"的矩阵运算，可以理解成用一个小矩阵（卷积核）
  在图像上滑动做"加权求和"，提取边缘、笔画等局部特征。
- 池化层：对局部区域取最大值，压缩尺寸、增强平移不变性。
- 全连接层：和你笔记里 MLP 章节的 W·x + b 完全一样，把卷积提取的特征映射到 10 个类别。
- 损失函数 + 反向传播 + 梯度下降：训练过程就是链式法则算梯度、然后 w = w - lr * grad。
- 数据增强：本质上是在"人为扩大训练数据分布"，让模型学到的决策边界覆盖更大范围，
  这也是为什么它能缓解"识别度窄"的问题——模型的泛化能力取决于训练时见过的数据分布。
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "mnist_cnn_v2.pt"  # 用新文件名保存，不会覆盖 v1 训练出来的 mnist_cnn.pt


class DigitCNN(nn.Module):
    """
    两层卷积 + 两层全连接网络，比 v1 多了 BatchNorm，配合数据增强让训练更稳。

    结构：
        输入 (1, 28, 28)
        -> 卷积1 (32 个 3x3 卷积核) -> BatchNorm -> ReLU -> 最大池化(2x2)   => (32, 14, 14)
        -> 卷积2 (64 个 3x3 卷积核) -> BatchNorm -> ReLU -> 最大池化(2x2)   => (64, 7, 7)
        -> 展平成向量 (64*7*7,)
        -> 全连接1 (128) -> ReLU -> Dropout
        -> 全连接2 (10)   => 10 个数字类别的得分（logits）
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(p=0.3)  # 数据增强+更大容量，dropout 也适当调大一点

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def get_dataloaders(batch_size=64, data_dir="./data"):
    """
    下载并加载 MNIST 数据集，返回训练集和测试集的 DataLoader。

    训练集额外加了几种随机形变（数据增强），测试集保持"干净"不加增强，
    这样评估准确率时用的还是标准 MNIST 分布，方便和 v1 公平比较。
    """
    normalize = transforms.Normalize((0.1307,), (0.3081,))

    train_transform = transforms.Compose([
        # 随机旋转 ±15 度：模拟写字时略微倾斜
        # 随机平移 10%：模拟数字没有完全居中
        # 随机缩放 0.85~1.15 倍：模拟数字写得偏大或偏小
        # 随机错切 ±10 度：模拟斜体/连笔造成的倾斜变形
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10),
        transforms.ToTensor(),
        normalize,
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=train_transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)
    return train_loader, test_loader


def train(model, train_loader, optimizer, epoch):
    """跑一个 epoch 的训练：前向传播 -> 算损失 -> 反向传播 -> 梯度下降更新参数。"""
    model.train()
    total_loss = 0.0
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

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
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    accuracy = correct / total
    print(f"测试集准确率: {accuracy * 100:.2f}%  ({correct}/{total})")
    return accuracy


def _preprocess_like_mnist(image_path, debug_save_path=None, blur_radius=0.6):
    """
    把任意一张图片处理成和 MNIST 训练数据"长得像"的 28x28 灰度图。

    步骤（在 v1 基础上多了一步高斯模糊）：
        1. 转灰度，找到背景色（用四个角的平均亮度判断背景是黑是白）
        2. 如果背景是白色，整体反色，变成"黑底白字"
        3. 二值化找到数字的前景像素，裁出最小外接矩形（去掉大片空白背景）
        4. 按长边缩放到 20x20 以内（保持宽高比，不拉伸变形）
        5. 粘贴到 28x28 黑色画布正中间
        6. 轻微高斯模糊：真实 MNIST 图片的笔画边缘是带灰度渐变的"软边"（扫描+
           抗锯齿的结果），而我们裁剪+二值化得到的边缘偏"硬"，加一点模糊能让
           输入更接近训练数据的样子，减少因为"边缘太锐利"造成的误判。
    """
    from PIL import Image, ImageFilter
    import numpy as np

    img = Image.open(image_path).convert("L")
    arr = np.array(img, dtype=np.float32)

    h, w = arr.shape
    corner = max(2, min(h, w) // 20)
    corners = np.concatenate([
        arr[:corner, :corner].ravel(), arr[:corner, -corner:].ravel(),
        arr[-corner:, :corner].ravel(), arr[-corner:, -corner:].ravel(),
    ])
    background_is_light = corners.mean() > 127

    if background_is_light:
        arr = 255.0 - arr

    threshold = 40.0
    mask = arr > threshold
    ys, xs = np.where(mask)

    if len(xs) == 0:
        canvas_img = Image.fromarray(arr.astype(np.uint8)).resize((28, 28))
    else:
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        pad_x = max(1, int((x1 - x0) * 0.1))
        pad_y = max(1, int((y1 - y0) * 0.1))
        x0, x1 = max(0, x0 - pad_x), min(w, x1 + pad_x + 1)
        y0, y1 = max(0, y0 - pad_y), min(h, y1 + pad_y + 1)
        digit = arr[y0:y1, x0:x1]

        dh, dw = digit.shape
        scale = 20.0 / max(dh, dw)
        new_h, new_w = max(1, round(dh * scale)), max(1, round(dw * scale))
        digit_img = Image.fromarray(digit.astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR)

        canvas_img = Image.new("L", (28, 28), color=0)
        offset = ((28 - new_w) // 2, (28 - new_h) // 2)
        canvas_img.paste(digit_img, offset)

    if blur_radius > 0:
        canvas_img = canvas_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    canvas = np.array(canvas_img, dtype=np.float32)

    if debug_save_path:
        Image.fromarray(canvas.astype(np.uint8)).save(debug_save_path)

    tensor = torch.from_numpy(canvas / 255.0).unsqueeze(0)  # (1, 28, 28)
    tensor = (tensor - 0.1307) / 0.3081
    return tensor.unsqueeze(0)  # (1, 1, 28, 28)


def predict_image(model, image_path, save_debug_image=True, tta_rounds=8):
    """
    对单张图片做预测，比 v1 多了"测试时增强"（TTA）：
    对同一张预处理好的 28x28 图片，做若干次轻微的随机平移+旋转，
    分别喂给模型算出概率分布，再把这些概率取平均，得到最终结果。

    直觉类比：与其只让模型看一眼、按第一印象下判断，不如让它"歪着头、
    挪一挪位置"多看几次，取一个综合意见——这样对手写风格的细微差异
    （笔画粗细、倾斜角度、位置偏移）更不敏感，识别范围自然更宽。

    tta_rounds=0 时退化成和 v1 一样的单次预测。
    """
    debug_path = None
    if save_debug_image:
        debug_path = os.path.splitext(image_path)[0] + "_debug28x28_v2.png"

    base_tensor = _preprocess_like_mnist(image_path, debug_save_path=debug_path)  # (1,1,28,28)

    model.eval()
    all_probs = []
    with torch.no_grad():
        # 第 0 轮：不做任何扰动的"原始"预测
        logits = model(base_tensor.to(DEVICE))
        all_probs.append(F.softmax(logits, dim=1))

        if tta_rounds > 0:
            # 用于 TTA 的轻微随机仿射变换：小角度旋转 + 小幅平移，
            # 幅度比训练时的增强小很多，因为这里只是"多个角度看一眼"，
            # 不需要模拟很夸张的书写变形。
            tta_transform = transforms.RandomAffine(degrees=8, translate=(0.06, 0.06))
            # 把归一化后的 tensor 还原回 0~1 图像再做仿射变换，变换完再重新归一化，
            # 避免直接对已经归一化（含负值）的 tensor 做旋转导致边缘出现异常值。
            img01 = base_tensor.squeeze(0) * 0.3081 + 0.1307  # 反归一化回 [0,1] 附近
            for _ in range(tta_rounds):
                augmented = tta_transform(img01).clamp(0, 1)
                augmented = (augmented - 0.1307) / 0.3081
                logits = model(augmented.unsqueeze(0).to(DEVICE))
                all_probs.append(F.softmax(logits, dim=1))

    probs = torch.stack(all_probs, dim=0).mean(dim=0).squeeze(0)
    pred = probs.argmax().item()

    print(f"预测结果: {pred}  (置信度 {probs[pred].item() * 100:.1f}%，"
          f"基于 {len(all_probs)} 次预测取平均)")
    print("各数字概率:")
    for digit, p in enumerate(probs.tolist()):
        print(f"  {digit}: {p * 100:5.1f}%")
    if debug_path:
        print(f"（已保存预处理后的 28x28 图片到 {debug_path}）")
    if probs[pred].item() < 0.5:
        print("提示：置信度依然偏低。如果原图是印刷体艺术字/图标风格的数字，"
              "而不是手写笔迹，就算做了数据增强和 TTA，也可能因为和训练分布"
              "（手写数字）差异太大而认不准——这种情况需要额外收集这类风格的"
              "数据重新训练，单靠增强/TTA 不能无限扩大识别范围。")
    return pred


def main():
    parser = argparse.ArgumentParser(description="基于 CNN 的手写数字识别（MNIST）—— v2 增强版")
    parser.add_argument("--epochs", type=int, default=8,
                         help="训练轮数（比 v1 默认多几轮，因为加了数据增强，模型需要多学几遍才能收敛）")
    parser.add_argument("--batch-size", type=int, default=64, help="批量大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--predict", type=str, default=None,
                         help="传入一张图片路径，用已训练好的模型直接预测，跳过训练")
    parser.add_argument("--tta-rounds", type=int, default=8,
                         help="预测时的测试时增强次数，0 表示关闭 TTA（退化成单次预测）")
    args = parser.parse_args()

    model = DigitCNN().to(DEVICE)

    if args.predict:
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            print(f"已加载模型: {MODEL_PATH}")
        else:
            print(f"未找到已训练模型 {MODEL_PATH}，请先不带 --predict 参数运行一次以完成训练。")
            print("注意：v2 用的是新模型结构（带 BatchNorm），不能直接加载 v1 的 mnist_cnn.pt。")
            return
        predict_image(model, args.predict, tta_rounds=args.tta_rounds)
        return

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
    print(f"（因为训练数据加了随机形变，这个数字可能比 v1 略低一点点，"
          f"属于正常现象——用一点点标准测试集准确率换来更宽的实际识别范围）")
    print(f"之后可以用 python mnist_cnn_v2.py --predict 你的图片.png 来做单图预测")


if __name__ == "__main__":
    main()
