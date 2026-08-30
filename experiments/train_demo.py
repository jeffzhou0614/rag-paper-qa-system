import torch
import torch.nn as nn
import torch.optim as optim

# ① 生成 100 个带噪声的训练数据：y = 3x + 2 + 随机噪声
x = torch.randn(100, 1)                    # 100 个随机 x，形状 (100, 1)
true_w, true_b = 3.0, 2.0                  # 真实的斜率和截距
y = true_w * x + true_b + torch.randn(100, 1) * 0.5  # y = 3x + 2 + 噪声

# ② 定义模型：一个线性层，输入 1 维，输出 1 维
model = nn.Linear(1, 1, bias=True)          # bias=True：学 w 也学 b

# ③ 损失函数：均方误差，衡量预测值和真实值的差距
loss_fn = nn.MSELoss()

# ④ 优化器：随机梯度下降，学习率 0.01，负责更新模型参数
optimizer = optim.SGD(model.parameters(), lr=0.01)

# ⑤ 训练循环
for epoch in range(100):
    y_pred = model(x)                       # forward：模型做预测
    loss = loss_fn(y_pred, y)               # 计算损失

    optimizer.zero_grad()                   # 清空上一次的梯度
    loss.backward()                         # backward：计算每个参数的梯度
    optimizer.step()                        # step：用梯度更新参数

    if (epoch + 1) % 20 == 0:               # 每 20 轮打印一次
        # 打印 loss 和模型学到的 w, b
        w, b = model.weight.item(), model.bias.item()
        print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.4f} | w={w:.2f} b={b:.2f}")