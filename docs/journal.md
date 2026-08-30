# 科研训练日志 · Day 0 — Day 6

> **2026 暑假 · 12 天科研训练计划**
> 核心方法：**读论文 → 复现代码 → 跑实验 → 写分析**
> 三条主线并行推进：
> - 🟦 **科研能力**（AI 为主，最终交付一个 RAG 学术论文问答系统）
> - 🟩 **CS 知识**（HCI 设计、计算机网络、软件工程）
> - 💰 **经济金融**（会计学 + 股票入门，服务下学期两门课）
>
> 本日志在每天任务结束后扩充，Day 7 起在末尾追加。

---

# 一、Day 0 · 起跑线：建立认知地图

## 1.1 科研方法：Keshav 三遍阅读法

论文阅读不是从第一页读到最后一页。全世界 CS 博士生入门的必读文章是 Keshav 的《How to Read a Paper》（只有两页），核心是**分三遍、由浅入深**：

| 遍数 | 时间 | 读什么 | 产出 |
|------|------|--------|------|
| **第一遍** | 5-10 分钟 | 标题 → 摘要 → 引言 → 章节标题 → 结论 | 判断"这篇和我有关吗？值不值得深读" |
| **第二遍** | ~1 小时 | 通读全文，**跳过证明和复杂公式** | 能用自己的话讲出"解决了什么问题、用了什么方法、效果如何" |
| **第三遍** | 数小时 | 脑中复现，质疑每个假设 | 能回答"如果我来改进，会怎么做" |

> **关键认知**：大部分论文只读第一遍就够了。真正值得第二遍的一学期也就几篇。第三遍只留给最重要的 2-3 篇。

配套工具链：
- **Zotero**：文献管理，浏览器插件一键保存，标签分类
- **Semantic Scholar**：有 TLDR 摘要、引用图谱、相关推荐
- **Research Rabbit**：输入一篇种子论文，自动生成引用关系图（文献雪球）

## 1.2 CS 学科全景：九大子领域

计算机科学按 ACM 标准分九大方向，按"离机器近→离人近"排列：

```
体系结构 → 操作系统 → 网络 → 编程语言/编译 → 数据库 → 算法 → 软件工程/HCI → 安全 → AI
（硬件）  （系统软件）（通信）  （语言）      （数据）  （理论）（工程）    （全栈） （智能）
```

每个方向一句话核心问题：
| 方向 | 核心问题 |
|------|---------|
| 算法与复杂性 | 这个问题有多难？有没有更快的解法？ |
| 体系结构 | CPU/GPU/内存怎么设计才更快更省电？ |
| 编程语言与编译 | 如何设计语言，并把它翻译成机器懂的 0/1？ |
| 操作系统 | 如何管理 CPU/内存/磁盘让所有程序和谐共处？ |
| 计算机网络 | 数据如何在地球两端机器间可靠传输？ |
| 数据库 | 如何高效存储海量数据并快速找到需要的那条？ |
| AI/ML | 如何让机器做通常需要人类智能的事？ |
| 安全与隐私 | 如何保护系统和数据不被破坏窃取？ |
| 软件工程/HCI | 如何高效写可靠软件？如何让人机交互更自然？ |

> **CS 的"会议文化"**：AI/ML/系统/安全领域，**顶级会议 > 期刊**（会议审稿 2-3 个月，期刊 1-2 年；CS 知识迭代太快等不起）。一篇 NeurIPS/CVPR/OSDI 的含金量超过多数期刊论文。这与数学、物理等传统学科完全相反。
>
> 读入门知识优先选**综述论文（Survey）**——发表在 ACM Computing Surveys 等期刊，专门写给非该领域专家的读者。

**我的三个兴趣方向**：计算机网络、人工智能、软件工程 & HCI。

## 1.3 金融第一课：股票是什么

用奶茶店例子一次性讲透核心概念：

- **股份**：你和两个朋友各出 10 万开奶茶店，每人持 1/3 份额
- **股权**：股份附带的**权利包**（分红权、表决权、知情权）
- **股票**：公司上市后，把股权拆成小份在交易所公开卖，每份是 1 股
- **股价**：市场上此时此刻有人愿意为 1 股出的价（**由买卖交易出来，不是公司定的**）
- **市值** = 股价 × 总股数（市场认为公司值多少钱）

**最重要的一课**：
```
股价 ≠ 公司真正值多少钱
股价 = 此刻最心急的买家愿意出的价
公司真值多少钱 → 看利润；市值 → 看市场情绪
```

### 苹果 vs 茅台实操对比（Day 0 记录的真实数据）
| | Apple | 贵州茅台 |
|------|------|------|
| 股价 | $341.38 | ¥1321 |
| 市值 | $5.01 万亿 | ¥1.65 万亿 |
| PE(TTM) | **40.87** | **19.96** |

- 股价无意义（苹果总股数 147 亿，茅台 12.5 亿，前者是后者 12 倍，所以市值差 22 倍）
- PE 高 = 市场相信它未来会赚更多钱。苹果(40) 是成长型，茅台(20) 是价值型

---

# 二、Day 1 · 环境搭建 + 训练循环 + Embedding

## 2.1 环境搭建（含踩坑记录）

| 组件 | 版本 | 用途 |
|------|------|------|
| Python | 3.10.8 | 语言基础 |
| PyTorch | 2.5.1+cu121 | 深度学习框架 |
| NumPy / Matplotlib | 1.26.4 / 3.7.1 | 数值计算 / 画图 |
| FAISS | 1.14.3 (CPU) | 向量检索 |
| sentence-transformers | 5.6.1 | 预训练 Embedding |
| Jupyter | 最新 | 交互式调试 |
| Git | 2.55.0 | 版本控制 |

**踩坑记录（重要经验）**：
1. **RTX 5060 兼容性问题**：显卡是 Blackwell 架构(sm_120)，PyTorch 2.5.1 只支持到 sm_90，报 `no kernel image available`。解决方案：小模型用 CPU（`CUDA_VISIBLE_DEVICES=-1` 绕过），大模型才需要升级 PyTorch nightly
2. **磁盘扩容**：C 盘只剩 2.4GB 装不下 PyTorch。E 盘备份后删除 → C 盘扩展卷，从 100GB → 300GB
3. **HuggingFace 被墙**：设 `HF_ENDPOINT=https://hf-mirror.com` 走镜像，缓存迁 D 盘 `HF_HOME=D:\huggingface_cache`
4. **Windows 下 PowerShell 与 cmd 语法不同**：`&&` 在 PowerShell 要换成 `;`，环境变量 `set` 要换成 `$env:`

## 2.2 训练循环五步（所有深度学习的骨架）

```python
for epoch in range(100):
    y_pred = model(x)          # ① forward：模型预测
    loss = loss_fn(y_pred, y)  # ② loss：算差距
    optimizer.zero_grad()      # ③ zero_grad：清空上次梯度
    loss.backward()            # ④ backward：计算每个参数的梯度
    optimizer.step()           # ⑤ step：按梯度更新参数
```

从最简单的线性回归到 GPT-4 都长这样。验证实验：用 y=3x+2+噪声 训练线性层，100 轮后 w→2.60, b→1.92（逐步逼近真实值 3 和 2）。

## 2.3 Embedding 初体验

**Embedding 的本质**：把离散文字变成稠密向量，让语义相近的东西在向量空间中相近。

验证实验（sentence-transformers 的 all-MiniLM-L6-v2，384 维）：
```
相似度 1.000 | 猫在垫子上        （和自己比）
相似度 0.903 | 一只猫坐在毯子上   （近同义）
相似度 0.783 | 狗在沙发上        （同结构，不同动物）
相似度 0.510 | 今天天气很好      （无关，模型保守）
相似度 0.478 | Python 编程语言   （无关）
```

**词类比**（Word2Vec 论文最著名的发现）：
```
国王 - 男人 + 女人 ≈ 王后    相似度 0.613
```
向量可以做**语义算术**。这是后面所有 Embedding 应用的理论基石。

## 2.4 金融：会计等式

```
资产 = 负债 + 所有者权益
（你有的）=（你欠的）+（你的）
```
- 资产：现金、存货、设备、房产（你拥有的）
- 负债：借款、应付账款（你欠的）
- 权益：初始投资 + 赚的钱 - 分的钱（真正属于你的）

买房例子：100 万 = 贷款 70 万 + 首付 30 万。**任何交易都必须保持等式平衡，否则账记错了。**

---

# 三、Day 2 · Word2Vec 精读 + 借贷记账

## 3.1 Word2Vec 论文（Mikolov et al., 2013）

### 要解决的问题
之前表示词用 one-hot 或 N-gram：
- **one-hot**：每个词一个独立维度，向量长度=词表大小(几十万)。"猫"和"狗"的距离跟"猫"和"电脑"一样，模型毫无语义概念
- **N-gram**：基于统计计数，词汇表一大计算量平方爆炸

### 两个模型（互为镜像）
| | CBOW | Skip-gram |
|------|------|------|
| 输入 | 上下文词（多个） | 中心词（一个） |
| 输出 | 中心词 | 上下文词（多个） |
| 适合 | 大语料、高频词 | 小语料、罕见词 |
| 思路 | 用周围猜中间 | 给一个词猜周围 |

### Skip-gram 完整数据流（理解的关键）
```
"cat"(中心词, 索引1)
  ↓ one-hot 向量 (1×10)
  ↓ × W (10×4)  —— 实际是查表，取 W 第 1 行
  ↓ 得到 "cat" 的词向量 h (1×4)  ← 这才是最终想要的 Embedding
  ↓ × W' (4×10)
  ↓ 每个词一个得分 (1×10)
  ↓ softmax
  ↓ 每个词的概率
  ↓ 对比真实目标 "sat"，loss = -log(概率)
  ↓ backward 更新 W 和 W'
```

### Negative Sampling（核心优化）
把"从 50000 词里挑一个正确答案"的多分类问题，变成"这 6 个搭配对不对"的二分类问题（1 正样本 + 5 负样本），**计算量降 8000 倍**。

- **采样概率 ∝ 词频^(3/4)**：高频词(the/a/is)降权，低频词升权，让分布更均匀
- **为什么随机抽也有效**：大多数负样本梯度近零，不需要全算；随机抽样是对全局梯度的**无偏估计**（和 SGD 用 mini-batch 估计全量梯度同一数学原理）；偶尔抽到的坏负样本被大数定律稀释

## 3.2 关键认知（贯穿整个训练的核心理解）

**Embedding 是查表操作，不是魔法**：`nn.Embedding` 就是一张大表，训练通过反向传播调整表里的数字。

**双 Embedding 架构**：
- `in_embed`：词作为"中心词"的向量（训练后**保留**）
- `out_embed`：词作为"上下文词"的向量（训练后丢弃）
- 同一个词有两种角色，就像同一个人既是"说话者"又是"被提到的对象"

**语义相似是间接塑造的**（Day 3 才彻底想通）：
> cat 和 dog 语义接近，**不是因为有 (cat, dog) 训练对**。而是因为它俩都和 sat/ate/is 形成正样本，被同一个 `out_embed["sat"]` 锚点拉向相同方向。最终 in_embed["cat"] ≈ in_embed["dog"]。

## 3.3 金融：借贷记账法

**铁律：有借必有贷，借贷必相等**（每笔交易至少影响两个账户，方向相反金额相等）

从会计等式推导方向规则：
```
资产 = 负债 + 权益（写成三列：左边 | 右边 | 右边）
借方 = 左边，贷方 = 右边
→ 资产增加记借方，负债/权益增加记贷方
→ 收入(权益增加)记贷方，费用(权益减少)记借方
```

口诀：**借增资产费，贷增负债权益收**

两个场景分录：
```
场景① 买电脑：借固定资产 5000 / 贷现金 5000
场景② 卖奶茶：借现金 15 / 贷收入 15；借成本 8 / 贷存货 8
```

---

# 四、Day 3 · Skip-gram 复现 + 利润表

## 4.1 代码复现思路（从零，非调包）

```
① 语料加载 + 词表构建（word2idx/idx2word）
② 训练对生成（窗口±2，中心词周围词都是正样本）
③ SkipGram 模型类（双 Embedding）
④ 负采样（torch.multinomial 批量）
⑤ Negative Sampling Loss（正推近负推远）
⑥ 训练循环（随机打乱 → 分批 → forward → backward → step）
⑦ 评估（余弦相似度）
```

## 4.2 关键函数详解

**词表构建**：`min_count` 控制词表大小。太小噪声大，太大丢失信息。本次 v3 用 min_count=3。

**训练对生成**：
```python
WINDOW_SIZE = 2
for pos, center_idx in enumerate(index_sequence):
    start = max(0, pos - WINDOW_SIZE)
    end = min(len(index_sequence), pos + WINDOW_SIZE + 1)
    for ctx_pos in range(start, end):
        if ctx_pos == pos: continue
        training_pairs.append((center_idx, index_sequence[ctx_pos]))
```

**SkipGram 模型**：in_embed 和 out_embed 两张独立的 `nn.Embedding(vocab_size, embed_dim)`，初始化用均匀分布 `[-0.5/embed_dim, 0.5/embed_dim]`（和原论文一致）。

**负采样（torch.multinomial）**：
```python
word_freq_smooth = word_freq ** 0.75   # 平滑词频
neg_sampling_probs = word_freq_smooth / word_freq_smooth.sum()
neg = torch.multinomial(probs, num_samples=batch*num_neg, replacement=True)
```
一条调用替代 v1 里 136 次 Python for 循环，速度提升 ~100 倍。

**Loss 函数（核心）**：
```python
pos_score = (center_vec * pos_vec).sum(dim=1)      # 正样本点积
pos_loss = -log(sigmoid(pos_score) + 1e-10)        # 希望点积大

neg_score = (center_vec.unsqueeze(1) * neg_vec).sum(dim=2)
neg_loss = -log(sigmoid(-neg_score) + 1e-10)       # 注意负号！希望点积小
```
- `unsqueeze(1)`：把 center_vec 从 (batch, dim) 扩成 (batch, 1, dim)，才能和 neg_vec (batch, num_neg, dim) 广播
- `-neg_score` 的负号：neg_score 小 → -neg_score 大 → sigmoid 接近 1 → loss 接近 0，把"希望点积小"变成"loss 接近 0"

## 4.3 实验效果（三版迭代 + 控制变量对比）

| 版本 | 语料 | 词表 | loss | 结果 |
|------|------|------|------|------|
| v1 | 8 句手写 | 17 | 1.91→1.75 | cat-dog 相似 0.629，方法验证成功但语料太小 |
| v2 | 461 词 | 72 | 2.14→2.05 | loss 几乎不动，词表太小 |
| v2 调参 | 461 词 | 72 | 坍缩 | 所有相似度 0.999，向量坍缩 |
| **v3** | **Brown 5 万词** | **2264** | **0.86→0.68** | **健康收敛，部分语义可辨** |

**控制变量教训**（这是科研最宝贵的部分）：
1. **batch=全量(1130) 杀死 SGD 随机性** → 每轮只有一个梯度方向，模型陷入鞍点，所有向量坍缩到同一点
2. **语料太小** → loss 不动或坍缩，验证了 **Word2Vec 效果 = 数据量的函数**，原论文用 60 亿词不是可选项是必要条件
3. v3 最优超参：embed_dim=100, num_neg=5, lr=0.003, batch=512, epochs=100

## 4.4 可视化分析

- **loss 曲线**：0.86→0.68 平滑下降无抖动 = 超参合适。loss 不降≠代码错（数据不足），loss 降到 0 = 过拟合
- **PCA 2D 投影**：good-great、week-month 在 2D 空间靠近，说明学到局部语义；但 man-woman 未靠近，说明 5 万词不够学全局语义聚类

## 4.5 金融：利润表

```
营业收入 30,000
- 营业成本 12,000
= 毛利 18,000
- 房租 5,000
- 工资 4,000
- 水电 500
= 净利润 8,500
```

- **毛利** = 收入 - 直接成本（产品本身盈利力）
- **净利润** = 毛利 - 间接费用（真正装进口袋）
- 利润表 = 一段时间的"录像"（赚钱过程）
- **净利润 → 流入 → 资产负债表的所有者权益**

---

# 五、Day 4 · Attention 精读 + 资产负债表

## 5.1 Attention Is All You Need（Vaswani et al., 2017）

### 标题在否定谁
Transformer 本身也是 Encoder-Decoder 架构。标题真正否定的是 **RNN/LSTM**——它们必须按顺序处理序列（词1→词2→词3），无法并行、训练慢、长距离依赖梯度消失。Transformer 让所有词同时计算。

### 三个核心创新

**① Scaled Dot-Product Attention**：
```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```
- QK^T：每对词计算匹配得分
- ÷√d_k：防止得分太大导致 softmax 极端化、梯度消失（d_k=512 时点积方差=512，softmax 会集中在最大值）
- softmax：得分变概率（每行和为 1）
- ×V：按权重取 V 加权和

**② Multi-Head Attention**：8 个头并行，每个头在 d_k=64 的低维子空间做 Attention，关注不同关系（语法/指代/修饰/介词），最后拼接 + W_O 投影。计算量和单头相同。

**③ Positional Encoding**：
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```
Self-Attention 不感知词序（"我爱你"="你爱我"）。位置编码给每个位置一个正弦波指纹。**用正弦函数的核心动机是可外推到训练时未见过的更长序列**（sin(pos+k) 可由 sin(pos)/cos(pos) 线性表示），不需要额外参数是次要好处。

### QKV 的本质
同一个输入 x × 三个不同的矩阵 W_Q/W_K/W_V。W 是共享参数（所有词用同一套），但算出的 Q/K/V 每个词不同（因为 x 不同）。这和 Word2Vec 的查表一个道理。

### Self-Attention vs 传统 Attention
- 传统 Attention：Q 来自 Decoder，K/V 来自 Encoder（两个序列之间）
- Self-Attention：Q/K/V 全来自同一序列（序列自己注意自己）

## 5.2 金融：资产负债表

某一瞬间的**快照**（vs 利润表的录像）：
```
资产（现金、存货、设备、押金）= 负债（借款、应付）+ 权益（初始投资、未分配利润）
```
- 利润表净利润 → 未分配利润 → 权益（两张表通过"未分配利润"连接）

## 5.3 HCI：Nielsen 十原则

1. **状态可见**：系统在干嘛要让用户看到（进度条）
2. **真实世界匹配**：说人话别用术语（"已送达"而非"ACK已投递"）
3. **用户可控**：能反悔撤销（Ctrl+Z、回收站）
4. **一致性**：同一件事同一套操作（所有App设置图标是齿轮）
5. **防错**：犯错前拦住（发邮件忘附件的提醒）
6. **减轻记忆**：系统记住用户不用记（自动填充密码）
7. **效率**：老手有捷径（快捷键、长按）
8. **简约**：只放此刻需要的信息（Google首页一个框）
9. **错误处理**：说清原因和解决方案（"文件过大，压缩到25MB"而非"上传失败"）
10. **帮助文档**：好查找、分步骤

---

# 六、Day 5 · Attention 复现 + 现金流量表

## 6.1 代码复现（三个组件）

```
① scaled_dot_product_attention(Q, K, V, mask) → 返回 (output, attn_weights)
② MultiHeadAttention(d_model, num_heads)       → W_Q/W_K/W_V/W_O 四个 Linear
③ positional_encoding(seq_len, d_model)        → sin/cos 无参数
```

## 6.2 关键实现细节（最容易卡住的地方）

**`K.transpose(-2, -1)`**：交换最后两维。Q 是 (..., seq_len, d_k)，K^T 是 (..., d_k, seq_len)，相乘得 (..., seq_len, seq_len)——每对词的得分矩阵。转置让点积发生在 d_k 维度上。

**拆头和拼头（Multi-Head 的核心）**：
```python
# 拆头：d_model → num_heads × d_k
Q = Q.view(batch, seq_len, num_heads, d_k).transpose(1, 2)
# (batch, seq_len, 512) → (batch, seq_len, 8, 64) → (batch, 8, seq_len, 64)

# 拼头：num_heads × d_k → d_model
attn_output = attn_output.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
# (batch, 8, seq_len, 64) → (batch, seq_len, 8, 64) → (batch, seq_len, 512)
```
- `view` 拆分维度，`transpose` 交换位置，两者各司其职（view 不改变内存顺序，transpose 改变维度位置）
- `.contiguous()` 必须加：transpose 后内存不连续，`.view()` 要求连续内存

**mask 判断**：必须 `if mask is not None`，不能 `if mask:`（tensor 无法转 bool，会报错）。

**forward 的调用机制**：`mha(x)` 自动触发 `mha.forward(x)`（PyTorch 的 `__call__` 内部调用 forward）。

## 6.3 核心实验：方案 A vs B（控制变量对比）

**测试句**："The animal didn't cross the street because it was too wide"（歧义：it 指 animal 还是 street？）

| 方案 | Q/K/V 来源 | "it" 对 "animal" 的权重 | "it" 对 "street" 的权重 | 分布 |
|------|------|------|------|------|
| **A** | 随机 W 矩阵投影 | 0.086 | 0.081 | 均匀 ~0.083 |
| **B** | 原始词向量（sentence-transformers） | **0.017** | **0.098** | 有语义结构 |

### 结论（两条关键认知）
1. **架构本身不产生智能**：未训练的 W 矩阵让 Attention 均匀化，智能来自训练/预训练，不是来自 Attention 公式本身
2. **好的 Embedding 即使不经训练也能让 Attention 感知语义**：方案 B 中 "it" 给了 "street" 约 6 倍于 "animal" 的关注，正确捕捉了指代关系

> **方案 B 正是 RAG 检索的底层原理**：用户问题的 Embedding 直接和文档 Embedding 算余弦相似度，中间不插任何随机矩阵。

## 6.4 金融：现金流量表 + 三表关系

**现金流量表回答**：利润是正的，现金却少了，去哪了？

| 类别 | 说明 |
|------|------|
| 经营活动 | 卖货收现、付工资房租 |
| 投资活动 | 买设备、扩建 |
| 筹资活动 | 借钱、还钱、股东投入、分红 |

**三张表的核心关系**：
```
① 利润表净利润 → 资产负债表"未分配利润"
② 现金流量表期末现金 = 资产负债表期初现金 + 净增加
③ 净利润 ≠ 现金增加：赊账、折旧、还款本金、存货变动——现金流量表给出完整解释
```

**三表本质**：
- 利润表 = 权责发生制（货发出就算收入，不管收到钱没）
- 现金流量表 = 收付实现制（钱真到了才算）
- 资产负债表 = 两端连接的锚点

---

# 七、Day 6 · RAG 论文 + NLP 演进线

## 7.1 RAG 奠基论文（Lewis et al., 2020）

**核心思想**：LLM 参数固定，知识会过时、会编造（幻觉）。RAG 在生成答案**之前**，先从外部知识库检索相关文档，把文档内容和问题一起喂给 LLM。

**架构**：
```
问题 → Retriever(DPR = Embedding + 向量检索) → top-k 文档 → Generator(LLM) → 答案
```

**核心区别**：普通 LLM = 闭卷考试（靠记忆，记不住就编）；RAG = 开卷考试（先查资料再答题，还能引用来源）。

## 7.2 RAG 综述（Huang & Huang 2024, ACM Computing Surveys）

**四阶段框架**：
| 阶段 | 做什么 | 对应我的系统 |
|------|------|------|
| Pre-retrieval | 改写/优化查询 | 暂未做 |
| Retrieval | 向量检索返回 top-k | Day 7 的 FAISS |
| Post-retrieval | 过滤噪声、整合碎片 | chunk 重叠策略 |
| Generation | 文档+问题 → LLM 生成 | Day 7 的 generator |

**关键发现**：
1. **检索器质量 > LLM 大小**——好检索 + 小模型 能赢 差检索 + 大模型
2. 密集检索(Dense) 全面碾压 BM25(稀疏关键词匹配)
3. Post-retrieval 和 Generation 阶段研究不足 → **这是我可以切入的科研方向**

## 7.3 NLP 技术演进线（把 Day 2-6 全部串起来）

```
2013  one-hot（词孤立，维度=词表大小）
  ↓ 解决痛点
2013  Word2Vec（低维稠密向量，相似词靠近）—— 但一个词永远一个固定向量
  ↓ 问题："bank" 在 "river bank" 和 "bank account" 应该是两个意思
2017  Transformer（Self-Attention 让词根据上下文动态生成向量）
  ↓ 但 Transformer 只是架构，需要预训练才懂语言
2018  BERT（Encoder 双向预训练：填空 + 下一句预测）
2018  GPT-1/2/3（Decoder 单向预训练：预测下一个词，越大涌现能力越强）
  ↓ 问题：GPT 再大，参数也是固定的，知识会过时、会编造
2020  RAG（生成前先检索外部知识库，开卷答题）
2022  ChatGPT/InstructGPT（RLHF 让模型学会对话、遵循指令）
2023+ Agent / 多模态（让 LLM 会用工具、会规划、能看图）
```

**我在演进线上的位置**：
```
one-hot → Word2Vec → GloVe → Transformer → BERT → GPT → RAG → Agent
            ✅Day3      (提过)   ✅✅Day4-5            ✅Day6-7
```
抓住了两端（词的表示怎么来 + 知识怎么外挂），中间用 Transformer 连接。

## 7.4 HCI 经典：Bush《As We May Think》(1945)

**背景**：写于 1945 年，那时还没有个人电脑、鼠标、互联网。Bush 是二战美国科研统帅，问的问题是：科学家造出了原子弹，接下来用什么工具扩展人类心智？

**核心构想 Memex（memory extender）**：一台私人机械化图书馆，把个人所有书/笔记/信件拍成微缩胶卷存进去，人可以建立"联想路径"(trails) 把任意两份资料链接起来。

**三大思想（后来都实现了）**：
| 思想 | 1945 原型 | 后来实现 |
|------|------|------|
| 超文本链接 | 联想路径 | 万维网超链接(1989) |
| 个人知识库 | 索引化个人资料 | 个人电脑+搜索引擎 |
| 人机交互界面 | 键盘+投影屏 | 鼠标/图形界面/触摸屏 |

**关键洞察**：人类大脑是**联想式**运作（想起一件事跳到相关的事），当时的图书馆是**索引式**（按字母编号排列）。Memex 要让机器模拟大脑，而非强迫大脑适应机器。

### 延伸思考：Google vs RAG，哪个更"联想式"？
- **Google = 索引式**：关键词 → 字符串匹配。搜"苹果"只能搜到含"苹果"两个字的网页，搜不到只说"乔布斯""iPhone"但没写"苹果"的网页
- **RAG = 联想式**：Embedding 把"苹果"和"水果公司""iPhone"映射到向量空间相近位置，即使文本没有一个相同字，只要含义接近相似度就高
- **结论**：RAG 才更接近 Bush 设想的联想式知识库——Google 帮你"找到你已经在找的东西"，RAG 帮你"找到你不知道在哪、但含义相关的东西"

## 7.5 金融：PE 市盈率

```
PE = 股价 ÷ 每股净利润 = 总市值 ÷ 总净利润
市场愿为每 1 元净利润付多少钱
```

| PE | 含义 |
|------|------|
| 20 | 利润稳定，不指望爆发（茅台） |
| 40 | 相信未来增长，付溢价（苹果） |
| 100+ | 赌未来，现在几乎没利润（AI 公司） |
| 负 | 公司亏损，PE 无意义 |

**现实案例**：茅台净利润为正但现金流为负——因为囤基酒（存货增加）、扩产能（资本支出）、高分红，正是 Day 5 三表关系的现实印证。

---

# 八、三条主线 · 阶段性总结（截至 Day 6）

## 8.1 🟦 科研能力（读 → 写 → 跑 → 分析）

| 能力 | 成果 |
|------|------|
| **读** | 精读 2 篇（Word2Vec、Attention），泛读 3 篇（RAG 奠基、RAG 综述、Bush 1945），全部有笔记 |
| **写** | Skip-gram 和 Attention 从零复现（理解公式后自己写，非 clone） |
| **跑** | Brown 5 万词训练，loss 曲线 + PCA 可视化 |
| **分析** | 三版 skip-gram 迭代 + 方案 A/B 对比，能解释"为什么" |

## 8.2 🟩 CS 知识

- **AI 主线**：Embedding(静态) → Attention(动态) → RAG(外挂)，完整一条线
- **HCI**：Norman 五概念 + Nielsen 十原则 + Bush Memex（从设计原则到思想源头）
- **网络**：Day 8 待补（TCP/HTTP/TLS）

## 8.3 💰 金融（会计 + 股票）

完整链条：会计恒等式 → 借贷记账 → 利润表 → 资产负债表 → 现金流量表 → 三表关系 → PE 估值。直接服务下学期《会计学原理》《中级微观经济学》。

## 8.4 代码资产（Git 已提交 5 次）

| 文件 | 内容 |
|------|------|
| train_demo.py | 线性回归训练循环 |
| embedding_demo.py | Embedding + 词类比 |
| skipgram_v2.py | Skip-gram 从零（Brown Corpus，min_count=3） |
| plot_analysis.py | loss 曲线 + PCA |
| attention.py | Attention + Multi-Head + Positional Encoding |

---

# 八、Day 7 · RAG 检索管线搭建（最终系统的核心引擎）

## 8.1 金融：股票基础

用奶茶店上市例子讲透：
- **一级市场(IPO)**：公司第一次把股票卖给公众，钱进公司口袋
- **二级市场**：之后股民之间买卖，钱不进公司
- **股价** = 二级市场此刻成交价；**市值** = 股价 × 总股数
- **上市好处**：融资（不欠债）、创始人和早期股东套现、提升知名度
- **上市代价**：定期公开财报（没有隐私）、股权稀释、短期股价压力

## 8.2 四个模块（从零写，每层都理解原理）

```
chunker.py   ① PDF 提取 + chunk 切分（滑窗 + 重叠）
embedder.py  ② chunk → 384 维向量（sentence-transformers）
retriever.py ③ FAISS 索引 + top-3 相似度检索
generator.py ④ Prompt 拼接 + DeepSeek API 生成答案
```

### 8.2.1 chunker.py
- `extract_text_from_pdf`：用 `pypdf` 逐页提取文本
- `chunk_text`：滑窗切分，`step = chunk_size - overlap`（默认 500/100）
- **为什么 overlap**：防止一句话被腰斩在 chunk 边界，检索时命中哪个 chunk 都能看到完整句子
- Word2Vec 论文 → 97 个 chunk

### 8.2.2 embedder.py
- `load_embedder`：加载 all-MiniLM-L6-v2，**关键坑**——RTX 5060(sm_120) 与 PyTorch 不兼容，必须 `device="cpu"` 强制 CPU，且 `HF_HOME` 用代码内 `os.environ` 指定（依赖环境变量不可靠）
- `embed_texts`：`model.encode(texts)` 一行，返回 (N, 384)
- **为什么多个词 → 一个向量**：tokenize 后每个 token 过 Transformer(Self-Attention 融合上下文) → mean pooling 平均 → 一个 384 维语义摘要

### 8.2.3 retriever.py
- `build_index`：`faiss.IndexFlatL2(dim)` + `add(embeddings.astype(float32))`
- `search`：`reshape(1,-1).astype(float32)` → `index.search(query, top_k)`
- FAISS 要求 float32；IndexFlatL2 用欧氏距离（越小越相似）
- **检索结果验证**：问 "What is negative sampling?"，第一名命中论文里讲负采样采样的段落，甚至命中复杂度公式 Q = C×(D+D×log2V)

### 8.2.4 generator.py
- `load_api_key`：从 `api_key.txt` 读 key（不硬编码、不进 Git，.gitignore 已排除）
- `build_prompt`：系统指令 + 编号片段 + 用户问题 + "引用时标注片段编号"
- `generate_answer`：`client.chat.completions.create(model="deepseek-chat", ...)`
- `create_client`：OpenAI 兼容客户端，`base_url="https://api.deepseek.com"`

### 8.2.5 端到端结果
DeepSeek 生成的答案准确解释了负采样，正确指出「避免全词表 softmax 的昂贵计算」，并标注了 [片段1][片段2] 引用来源。**整个 RAG 管线完整打通。**

## 8.3 关键认知

**RAG 检索 = Day 5 方案 B 的工程化**：
```
问题 Embedding 直接和 chunk Embedding 算相似度（FAISS），
中间不插随机矩阵 → 语义关系直接驱动检索
```

**安全教训**：API key 绝不能在对话/代码里明文暴露。正确做法——存 `api_key.txt` + `.gitignore` 排除 + 泄露后立即重新生成。

---

# 九、Day 8 · 系统落地：从命令行到网页 + 网络原理

## 9.1 金融：股票交易

```
交易流程：开户→银证转账→下单(市价/限价)→撮合→交割
市价单 = 立即成交；限价单 = 指定价格
A股 T+1 ±10%；美股 T+0 无涨跌幅；港股 T+0
盘口：买一/卖一之间的差价 = 流动性成本
买入按卖一价，卖出按买一价
```

## 9.2 系统架构：从四个脚本到完整应用

之前 Day 7 的四个脚本（chunker/embedder/retriever/generator）是命令行工具。今天用 `pipeline.py` 统一封装成 `RAGPipeline` 类，再加 `api.py`（FastAPI 后端）+ `static/index.html`（前端），变成完整网页应用。

```
浏览器(index.html) → HTTP → FastAPI(api.py) → RAGPipeline(pipeline.py) → DeepSeek API
```

### 9.2.1 pipeline.py — 多论文管理器
- 全局状态：chunks（所有论文的 chunk）、metadata（每个 chunk 的 {"paper", "chunk_idx"}）、FAISS 索引
- `load_pdf` / `load_papers_dir`：加载一篇/目录下所有 PDF
- `rebuild_index`：所有 chunk 编码 + 重建 FAISS
- `search(question, top_k, papers)`：支持论文过滤
- `answer`：检索 + 生成

### 9.2.2 api.py — 四个端点
- `GET /` → 返回前端页面（禁用缓存）
- `GET /papers` → 已索引论文列表
- `POST /upload` → 上传 PDF
- `POST /ask` → 提问（支持 papers 过滤）

### 9.2.3 前端 index.html
- 论文勾选（控制检索范围）、搜索框、答案区、可展开的引用卡片、上传按钮
- 深色简洁风格，符合 Nielsen 十原则（状态可见、反馈、简约）

## 9.3 踩坑记录（这天的核心教训）

| 坑 | 现象 | 根因 | 修复 |
|------|------|------|------|
| **fetch_k 截断 bug** | 限定单篇论文检索返回 0 结果 | `fetch_k = top_k*5`，目标论文 chunk 排太靠后被截断 | 有过滤时检索全库 `len(chunks)` |
| **HTML 特殊字符** | 引用来源栏空白 | chunk 里的 `<` `>` `×` 破坏 innerHTML | `escapeHtml` 转义（顺带防 XSS） |
| **浏览器缓存** | 改了前端不生效 | 浏览器用旧 JS | `Cache-Control: no-cache` |
| **空列表过滤** | 传 `[]` 返回 0 结果 | `[]` 被当成过滤条件 | 空列表视为「检索全部」 |
| **同名重复上传** | 重复索引 | 无去重 | `load_pdf` 检查 `self.papers` |

**最难的 bug（fetch_k）**：`"What is sampling?"` 在全库检索时，RAGsurvey.pdf 霸占前 20 名（大综述大量讨论 sampling），word2vec 的负采样段落被挤到后面，`top_k*5` 的截断让它永远检索不到。这是「限定子集检索 + 子集相关项排名靠后」的典型边界条件。

## 9.4 Prompt 优化

- 从「死板地先一句话定义」改为「根据问题类型自然决定详略」
- 片段带上论文名（`来自《word2vec.pdf》`）
- `temperature=0.3`（严谨）+ `max_tokens=2000`（允许长回答）

## 9.5 网络原理

```
浏览器 → DNS解析(域名→IP) → TCP三次握手(可靠连接) → TLS握手(加密) → HTTP请求/响应
```

| 协议 | 作用 |
|------|------|
| HTTP | 请求-响应的文本协议 |
| TCP | 可靠传输，三次握手，不丢不乱序 |
| DNS | 域名→IP（互联网电话簿） |
| TLS/HTTPS | 加密层，防中间人偷看 |

我的系统跑在 `http://127.0.0.1:8000`（本机明文），真实部署要换 `https://`。

## 9.6 系统现状

**已实现**：多论文加载 + FAISS 检索 + 论文过滤 + 上传 + 前端勾选 + 可展开引用卡片 + 来源标注 + 错误处理 + XSS 转义 + 同名去重。

**已知边界**：中文问题检索英文论文效果一般（Embedding 模型跨语言对齐弱）；扫描版 PDF 无法提取文字；未做用户认证和限流（本地使用不需要）。

## 9.7 系统全面测试（5 题考验 RAG）

论文库实际有 8 篇（4 英文 + 3 中文 + 1 行程表）。5 道题覆盖不同难度：

| 题 | 问题 | 结果 |
|----|------|------|
| 1 | CBOW vs Skip-gram 区别 | ✅ 满分，忠实引用 |
| 2 | Transformer 为何用位置编码 | ✅ 好，一处表述略绕 |
| 3 | RAG 主要挑战（challenges） | ⚠️ 命中参考文献区（噪声） |
| 3' | RAG 未来方向（future directions） | ✅ 换措辞后命中正文结论章节 |
| 4 | 宋代山水诗绘画意趣（中文） | ✅ 完美，跨领域也能处理 |
| 5 | 自注意力 vs 循环层复杂度 | ✅ 精确命中 attention.pdf 第 4 节 |

### 两个重要科研发现

**发现 1：参考文献区干扰检索**
- 问 "challenges"，检索命中参考文献列表（chunk 360、346），而非正文讲挑战的章节
- 原因：参考文献区密集出现 "RAG"、"Challenges" 等论文标题词，Embedding 误判为最相关
- 这是真实 RAG 系统的已知痛点（Post-retrieval 阶段要过滤噪声），亲手复现了

**发现 2：查询措辞决定检索质量**
- "challenges" → 命中噪声；"future directions / open problems" → 命中正文结论
- 印证 Day 6 综述结论：Pre-retrieval（查询改写）至关重要
- 用户问 "challenges"，系统应自动联想同义措辞一起检索

### 中文论文测试结论
- **中文问题 → 中文论文**：✅ 完美（all-MiniLM 对中↔中语义匹配好）
- **中文问题 → 英文论文**：⚠️ 弱（跨语言对齐不足）
- 结论：用户用什么语言的论文，就用什么语言提问，最自然

## 9.8 设计权衡：全量重编码 vs 增量索引

**发现**：每次上传新论文，`rebuild_index` 会把所有 chunk（包括旧论文）重新 Embedding 一遍。

- **现状**：`load_pdf` 追加 chunk → `rebuild_index` 全量重编码
- **浪费**：旧 chunk 的向量和之前一样，却被重算。论文越多浪费越严重（O(N)）
- **为何这样设计**：简单可靠，FAISS 的 IndexFlatL2 增量增删麻烦
- **对当前场景**：几篇到几十篇论文、几百到几千 chunk，重编码就几秒，够用
- **优化方向**：`load_pdf` 只编码新 chunk，`embed_texts` 增量 append，FAISS `index.add` 增量加

**教训**：简单 vs 高效 的权衡。全量重编码简单但 O(N)；增量索引高效但复杂（要处理删除、更新、元数据对齐）。当前场景选简单，是正确选择。

---

# 十、Day 9 · 网络安全 + RAG 参数实验 + HCI 分析

## 10.1 金融：基本面分析

六大指标：PE（越低越便宜）、PB（<3 安全）、ROE（>15% 优秀）、毛利率（越高产品力越强）、净利率、资产负债率（<60% 稳健）。茅台毛利率 90%+、ROE 30%+、PE 20 → 典型优质公司。基本面（值不值得买）vs 技术面（什么时候买）。

## 10.2 网络安全

### CIA 三元组
```
Confidentiality 机密性：数据不被偷看
Integrity      完整性：数据不被篡改
Availability   可用性：系统随时可用
```

### 我的系统安全状况
| 攻击 | 状态 | 说明 |
|------|------|------|
| SQL 注入 | ✅ 免疫 | 无数据库，用 FAISS + API |
| XSS | ✅ 已防御 | escapeHtml 转义 `<` `>` `&` |
| 路径遍历 | ✅ 恰好防住 | os.path.basename 剥掉 `../` |

### os.path.basename 防路径遍历原理
- 恶意文件名 `../../api_key.txt` → basename 后 `api_key.txt`（丢弃目录部分）
- 结果：文件安全落在 papers/ 内，跳不出目录
- 但仍需配合其他防御：同名覆盖、超大文件、恶意 PDF 内容

### 同名覆盖漏洞（今天修复的 bug）
- **漏洞**：上传同名 PDF 时，先 `open(dest, "wb")` 覆盖磁盘原文件，之后才在 `load_pdf` 里检查 self.papers 发现重复 → 磁盘被覆盖，但内存索引还报"已加载"
- **危害**：磁盘论文被覆盖，与内存索引不一致（本地危害小，公开网站危害大）
- **修复**：同名检查提前到写文件之前，重复返回 409 Conflict

### 文件/索引分离的设计
- **磁盘 papers/ 目录**（PDF 文件）和**内存 RAGPipeline**（chunks + FAISS 索引）是两个独立阶段
- 连接点只在「启动时」和「上传时」：读盘 → 切 chunk → 建索引
- 手动往 papers/ 塞文件，系统不感知，要重启才重新扫描

## 10.3 RAG 参数实验（严格版）

### 实验设计
- 3 个测试问题，每个指定一个"答案短语"（正确答案段落里独有的措辞）
- 检查答案短语在检索结果里排第几名
- 控制变量：单论文检索，只变 chunk_size / top_k

### 测试用例（答案短语先验证存在于原文）
| 问题 | 论文 | 答案短语 |
|------|------|---------|
| What is negative sampling? | word2vec.pdf | "sampling less from" |
| What is self-attention? | attention.pdf | "intra-attention" |
| What is retrieval-augmented generation? | RAG.pdf | "non-parametric" |

### 实验结果
**实验 1：chunk_size 对比（top_k=3 固定）**
| chunk_size | negative sampling | self-attention | RAG | 结论 |
|-----------|------------------|----------------|-----|------|
| 200 | ❌ 未进 top3 | ✅ 第1 | ✅ 第1 | 最差 |
| **500** | ✅ 第1 | ✅ 第1 | ✅ 第1 | **最优** |
| 1000 | ✅ 第1 | ✅ 第2 | ✅ 第1 | 略降 |

**实验 2：top_k 对比（chunk_size=500 固定）**
top_k=1/3/5 全部命中且答案短语都排第 1 —— 对清晰问题，top_k 不敏感。

### 核心发现：chunk_size 是「语义完整性 vs 聚焦度」的权衡
- **200 太小**：完整句子被腰斩成碎片，chunk 95 开头是 "ses the computational..."（半截句），Embedding 无法准确匹配，答案短语掉到第 5 名
- **500 最优**：恰好覆盖完整段落，语义聚焦，三个用例全部第 1
- **1000 太大**：混入无关内容，语义被稀释，self-attention 掉到第 2

数据证据：chunk_size=200 时，搜 negative sampling，正确答案 chunk 95/96 排到第 5、第 6 名；chunk_size=500 时排第 1。

### 实验设计教训
- 第一版实验用宽泛关键词（"sampling"、"softmax"）→ 命中率虚高 100%，无区分度
- 改进：用答案段落独有的短语 + 检查排名，才有真正区分度
- **检验条件必须足够苛刻，否则实验等于没做**

## 10.4 HCI 产品分析 + 取消按钮实现

### 用 Nielsen 十原则分析自己的系统
| 原则 | 评价 |
|------|------|
| 1 状态可见 | ✅ 加载提示、上传状态 |
| 2 真实世界匹配 | ✅ 自然语言按钮 |
| 3 用户可控 | ⚠️ 缺取消搜索（已修复） |
| 4 一致性 | ✅ 卡片、按钮格式统一 |
| 5 防错 | ❌ 上传无确认步骤 |
| 6 减轻记忆 | ✅ 论文列表自动加载 |
| 7 效率 | ⚠️ 无搜索历史/快捷键 |
| 8 简约 | ✅ 界面干净 |
| 9 错误处理 | ⚠️ 报错只说"失败"，没说该重试还是放弃 |
| 10 帮助文档 | ❌ 无（本地工具可接受） |

### 改进 1（已实现）：搜索取消按钮
- **前后端分工**：前端用 `AbortController` 中断 fetch，后端无需改动
- 核心机制：
  - `currentController = new AbortController()` 保存可取消请求
  - `fetch('/ask', { signal: currentController.signal })`
  - 点取消 → `currentController.abort()`
  - catch 里 `if (e.name !== 'AbortError')` 静默处理用户主动取消
- 搜索时显示取消按钮，平时隐藏

### 另两个可改进（未做）
- 上传加文件名确认（防错，原则 5）
- 错误提示区分「输入问题」vs「服务器问题」（原则 9）

---

# 十一、Day 10 · 复现分析报告 + SE 认知

## 11.1 金融：技术分析

- **MA（移动平均线）**：趋势方向，金叉买/死叉卖
- **MACD**：DIF=12日均线-26日均线，DEA=DIF的9日均线，柱状图=DIF-DEA，判断趋势强度和转折
- **RSI**：100×涨幅/(涨幅+跌幅)，>70超买(要跌)、<30超卖(要涨)
- 三个前提：价格反映一切、趋势持续、历史重演
- 基本面（买什么）vs 技术面（何时买）

## 11.2 复现分析报告

产出 `复现分析报告.md`，7 节结构：
1. 复现目标（NLP 演进线）
2. 论文算法概述（Word2Vec/Attention/RAG）
3. 实现方案（超参、组件、架构）
4. 实验结果（三版迭代 + 方案A/B + chunk_size）
5. 与论文对比（数据量差异）
6. 发现的问题（6 个踩坑）
7. 改进方向（6 个优化点）

### 澄清一个关键概念：方案 B 的 Attention
追问「方案 B 没有 W 矩阵，it 怎么关联 street 而非 animal」的澄清：
- 方案 B **有完整 Attention 计算流程**（QK^T/√d/softmax/×V 一步不少）
- 只是 Q/K/V 直接用原始词向量，**没有可学习的 W_Q/W_K/W_V 矩阵**
- "it 关联 street" 不是 Attention 算出来的，而是**词向量本身蕴含的语义关系**：it 和 street 都与 "wide"/"cross" 共现，被这些锚点拉近
- 这是二阶语义传递，和 Day 3 的"cat/dog 被同一锚点拉近"完全同构
- 精确表述：方案 B 是「无参数的 Attention」，方案 A 是「有参数但未训练的 Attention」

## 11.3 SE 认知

- **SDLC 六阶段**：需求→设计→编码→测试→部署→维护。我的项目走完 5 个，只差部署
- **瀑布 vs 敏捷 vs DevOps**：我的开发方式最像敏捷（迭代：做→测→改→再做）
- **测试金字塔**：单元(多)→集成(中)→E2E(少)。我偏 E2E（5题测试、参数实验），缺单元测试
- **Git 工作流**：小步提交、可回滚。单人项目 master 直推够用，团队要分支+PR

## 11.4 金融整合：知识链 + 行为金融 + 模拟交易

### 完整金融知识链条
```
经济学（Day 1-4 复习）：稀缺→机会成本→供需→均衡→弹性→边际效用
会计（Day 1-6）：会计等式→借贷记账→利润表→资产负债表→现金流量表→三表关系
股票（Day 7-10）：股票→交易机制→盘口→PE/PB/ROE→基本面→技术分析

核心连接点：
  利润表净利润 → 流入 → 资产负债表权益
  现金流量表期末现金 = 资产负债表期初+净增
  PE = 股价 ÷ 每股净利润（把会计的净利润和股票的股价连起来）
```

### 行为金融：五大偏差
| 偏差 | 含义 | 股市表现 |
|------|------|---------|
| 从众效应 | 别人买我也买 | 追涨杀跌，高位接盘 |
| 损失厌恶 | 亏 100 比赚 100 更痛 | 死扛亏损，不敢割肉 |
| 过度自信 | 以为能战胜市场 | 频繁交易，越交易越亏 |
| 处置效应 | 过早卖盈利、死扛亏损 | 赚小钱亏大钱 |
| 锚定效应 | 被某价格锚住 | "100买的，不回到100不卖" |

### 风险控制三工具
- 止损（固定比例/移动/支撑位）
- 仓位管理（分散投资，不全仓一只）
- 数学常识：跌 50% 需涨 100% 才能回本

### 投资纪律（5 条，通用且关键）
1. 不用急用的钱投资，只用闲钱
2. 永不 All-in 单只股票，分散到 3-5 只
3. 买入前先想好止损价，跌到位坚决执行
4. 不追涨杀跌，不因恐慌或贪婪做决策
5. 长期持有优质资产，减少频繁交易

## 11.5 GitHub 收尾：目录整理

### 整理方案
把杂乱的根目录整理成三层：
```
research_project/
├── 系统主体（根目录）：api/pipeline/chunker/embedder/retriever/generator/static
├── docs/：journal.md + 复现分析报告.md
└── experiments/：skip-gram/attention/参数实验等学习阶段脚本
```

### 关键约束
- 系统主体文件**留在根目录不动**——移动会破坏 import 关系（api.py `from pipeline import ...`）
- 用 `git mv` 移动（保留提交历史）
- 移动后 `param_experiment.py` 的 import 需加 `sys.path.insert` 指向根目录
- 验证：移动后 TestClient 测试 `/papers` 仍返回 8 篇论文

### 新增
- `README.md`：项目门面（架构、功能、快速开始、目录结构）
- `CHANGELOG.md`：按天记录的变更历史

---

# 十二、Day 12 · 知识全景图 + 学期规划 + 收官

## 12.1 知识全景图（12 天四条线）

### 🟦 AI 线（核心主线）
```
Embedding（静态语义，Word2Vec 复现）
  → Attention（动态上下文，Transformer 复现）
  → RAG（知识外挂，完整系统搭建）
```
- **论文**：精读 2 篇（Word2Vec、Attention），泛读 3 篇（RAG 奠基、RAG 综述、Bush 1945）
- **代码**：Skip-gram 从零、Attention 从零、RAG 系统四模块
- **实验**：三版 skip-gram 迭代、方案 A/B 对比、chunk_size 参数实验

### 🟩 CS 拓展线
- **HCI**：Norman 五概念 → Nielsen 十原则 → Bush Memex（思想源头）→ 分析自己的系统 + 实现取消按钮
- **网络**：HTTP/TCP/DNS/TLS，用自己搭的客户端-服务器系统理解
- **软件工程**：SDLC、瀑布/敏捷/DevOps、测试金字塔、Git 工作流

### 💰 金融线
```
会计：等式→借贷→三张表→三表关系
股票：是什么→交易→盘口→估值→基本面→技术面
行为金融：五大偏差 + 止损 + 仓位管理
```

### 科研能力线
```
读（三遍法）→ 写（复现代码）→ 跑（实验）→ 分析（控制变量）
工具：Zotero、Semantic Scholar、Research Rabbit
```

## 12.2 知识盲区清单

**AI 方向还想学**：
- BERT/GPT 的预训练细节（12 天跳过了）
- CNN/计算机视觉（完全没碰）
- 训练方法论：过拟合、正则化、交叉验证、batch norm

**其他方向还想学**：
- 网络：没实战过真实部署（Nginx、HTTPS 证书）
- 软件工程：单元测试没写（pytest）
- 数学：论文证明都跳过了

## 12.3 兴趣确认

**确认最感兴趣的方向：AI + HCI 的结合**（Human-AI Interaction / 可信 AI / 可解释 AI）。

理由：12 天里最兴奋的时刻，是看到"好的 Embedding 即使不经训练，也能让 Attention 感知语义"——这既是 AI 技术问题，又是 HCI 的"系统如何被用户信任"问题。RAG 系统里"引用来源能否提升用户信任"正是这个交叉点的体现。

## 12.4 学期中持续科研计划

- **每周 2 篇论文**：继续读 AI/HCI 交叉方向，用 Zotero 管理
- **每月复现 1 个算法**：从「读论文」到「写代码」保持手感
- **维护 GitHub 项目**：把 RAG 系统迭代成更完整的作品
- **找导师**：开学后带着这个项目 + 复现报告，接触可信 AI / Human-AI Interaction 方向的老师

## 12.5 12 天总结

### 最终交付物清单
| 类别 | 交付物 |
|------|--------|
| 论文 | 精读 2 篇 + 泛读 3 篇（都有笔记） |
| 代码 | Skip-gram、Attention 从零复现 + RAG 完整系统 |
| 实验 | 三版迭代 + 方案A/B + chunk_size 参数实验 |
| 报告 | 复现分析报告（7 节） + journal（12 天完整） |
| 系统 | 多论文 RAG 问答网页（含上传、过滤、引用、安全） |
| 金融 | 会计→股票知识链 + 术语表 + 投资纪律 |
| 规划 | 知识盲区清单 + 学期计划 + 兴趣确认 |

### 一句话总结
> 从「什么是向量」开始，12 天亲手复现了 Word2Vec 和 Attention 两个经典算法，从零搭建了一个能用的 RAG 学术论文问答系统，同时建立了 AI/HCI/网络/金融四方面的系统认知，确认了对「AI + HCI 交叉」的研究兴趣。

---

# 十三、结语

12 天科研训练至此完整闭环。核心方法「读论文 → 复现代码 → 跑实验 → 写分析」贯穿始终，交付了一个真实的、可运行的、有完整记录的系统。

下一步：带着这份成果进入大二，在数据结构、计算机系统概论、会计学原理、中级微观经济学的课程之外，持续往「AI + HCI」方向深耕。
