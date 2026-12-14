import type { MechanismContent } from "./types";

/** 第 3 章 图像分类：BoW 与 CNN 谱系 */
export const ch3Mechanism: MechanismContent = [
  {
    id: "bow",
    title: "BoW 词袋：把「文档分类」搬进图像",
    takeaway: "BoW 用「局部特征 → 视觉单词 → 频率直方图」三步，把图像变成无序的单词计数向量，交给线性分类器。",
    pipeline: ["密集/稀疏提取局部特征", "K-Means 聚类构建视觉词典", "特征量化到最近单词", "统计词频直方图", "SVM 分类"],
    paragraphs: [
      "BoW（Bag of Words）直接借鉴文本分类：文档可以由「单词出现频率」表示而忽略语序，图像也可以由「局部小块类型」表示而忽略空间布局。流程分三步——先用 SIFT/HOG 在图像上密集或按关键点提取局部描述子；对所有训练图的描述子跑 K-Means，每个聚类中心就是一个「视觉单词」，全部中心构成词典（典型规模 1000~20000 词）；再把每幅图的描述子量化到最近的视觉单词，统计词频得到直方图向量。",
      "词典规模是最重要的权衡：词典太小（几百词）时不同纹理被映射到同一个词，表达力不足；词典太大（数万词）时直方图稀疏、噪声大且 K-Means 计算昂贵。词频统计可用硬量化（每特征只投最近词）或软量化（按距离加权分配），后者通常略优但计算翻倍。直方图丢失空间信息是 BoW 的固有局限——「天空在山上」与「山在天空下」得到完全相同的直方图，后续的空间金字塔匹配（SPM）通过分区域统计部分弥补。",
      "BoW 的价值在课程里是「教学支点」：它把特征提取、聚类、量化、分类器训练全部串起来，是理解「传统视觉流水线」的最短完整案例。平台的 bow_animation 与 BowExplorer 两个交互案例分别演示了词典构建与直方图量化过程。",
    ],
    figures: [
      {
        src: "/assets/course/ch3/ch3-bow.jpg",
        caption: "BoW：视觉词典与直方图表示",
        explanation:
          "课件图完整展示了 BoW 的三步：左图为从多幅图像中提取的局部特征块，中图为 K-Means 聚类得到的视觉词典（每个圆盘是一个「单词」的原型图块），右图为每幅图像按词典统计的词频直方图。对比两个直方图就能看出：包含相同物体类别的图像，其「用词」分布相似——这正是分类器可以利用的信号。",
      },
    ],
    sources: [
      { label: "Sivic, Zisserman, Video Google: A Text Retrieval Approach to Object Matching in Videos, ICCV 2003", note: "把文本检索的 TF-IDF 词袋思想引入视觉" },
      { label: "Csurka et al., Visual Categorization with Bags of Keypoints, ECCV Workshop 2004", note: "BoW 用于图像分类的经典工作" },
      { label: "Lazebnik et al., Spatial Pyramid Matching, CVPR 2006", note: "在 BoW 上加入空间金字塔结构弥补空间信息损失" },
    ],
  },
  {
    id: "lenet",
    title: "LeNet-5：卷积网络的原型设计",
    takeaway: "1998 年的 LeNet-5 已经具备了现代 CNN 的全部要素——卷积、下采样、全连接与端到端梯度训练。",
    pipeline: ["输入 32×32 灰度图", "卷积层 C1", "下采样层 S2", "卷积层 C3", "全连接 + 输出"],
    paragraphs: [
      "LeNet-5 为美国邮政手写数字识别设计，输入 32×32 灰度图，输出 0~9 十类。结构为 C1 卷积（6 个 5×5 核）→ S2 平均池化 → C3 卷积（16 个核，部分连接）→ S5 池化 → F6 全连接（84 维，仿照 ASCII 字形设计）→ 高斯输出层。它验证了两个关键设计：权值共享让参数从全连接的数万级降到千级；「卷积 + 下采样」的重复堆叠可以逐层扩大感受野。",
      "以现代眼光看 LeNet-5 的细节同样有趣：激活用 tanh 而非 ReLU、下采样用平均池化而非最大池化、输出层用 RBF 距离而非交叉熵——这三处正是后来 AlexNet 改进的方向。C3 层的部分连接（16 个核只连接特定输入通道组合）在当时是为了打破对称性与减少计算，现代网络则完全采用全连接式的通道组合。",
      "LeNet-5 落后于时代的不是设计而是数据：手写数字集太小太规整，卷积网络的优势无法凸显。直到 ImageNet 提供了千万级图像，「卷积先验 + 大数据 + GPU」的组合才引爆深度学习革命——这提示我们，算法范式往往领先于它的时代条件。",
    ],
    figures: [
      {
        src: "/assets/course/ch3/ch3-lenet.jpg",
        caption: "LeNet-5 网络结构",
        explanation:
          "课件图标注了每层的尺寸变化：32×32 输入经 C1 得到 6 张 28×28 特征图，S2 下采样到 14×14，C3 输出 16 张 10×10，S4 再下采样到 5×5，最后经全连接输出 10 类。注意每过一次卷积特征图变小、通道数增加——「空间换通道」的等价交换贯穿所有 CNN。",
      },
    ],
    sources: [
      {
        label: "LeCun et al., Gradient-Based Learning Applied to Document Recognition, Proc. IEEE 1998",
        note: "LeNet-5 的原始论文",
        link: "https://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf",
      },
    ],
  },
  {
    id: "alexnet",
    title: "AlexNet：引爆革命的四个工程决策",
    takeaway: "AlexNet 的创新几乎都是工程性的——ReLU、Dropout、数据增强与 GPU 训练，组合起来把 ImageNet Top-5 错误率砍掉近一半。",
    pipeline: ["227×227 输入", "5 层卷积（GPU 分组）", "3 层全连接", "Softmax 输出 1000 类"],
    paragraphs: [
      "2012 年 AlexNet 以 15.3% 的 Top-5 错误率夺冠 ImageNet，比第二名（26.2%）低了近 11 个百分点。它的网络结构并不复杂——8 层（5 卷积 + 3 全连接），真正的突破在四个工程决策：其一，用 ReLU 替代 tanh，训练初期梯度不饱和，收敛速度快一个数量级；其二，用 Dropout（全连接层随机丢弃一半神经元）抑制过拟合，这对「训练集 120 万图但参数 6000 万」的失衡至关重要；其三，用大规模数据增强（随机裁剪、翻转、颜色扰动）免费扩充数据；其四，用两块 GTX 580 GPU 训练，把当时的训练极限提高了数倍。",
      "另一项容易被忽略的设计是局部响应归一化（LRN），在相邻卷积核响应间做横向抑制。这项设计后来被证明作用有限，BatchNorm 与更深的网络出现后即被淘汰——它提醒我们，区分「哪个创新真正有效」需要消融实验，AlexNet 论文本身也做了这项工作。",
      "AlexNet 的历史意义在于证明了「卷积先验 + 大数据 + GPU 算力」的乘法效应。此后所有视觉网络的进步都可以拆解为在这三个维度上的持续改进：数据从 ImageNet 扩大到网络级语料，算力从两块 GPU 到千卡集群，架构从 AlexNet 到 ResNet、ViT。",
    ],
    sources: [
      {
        label: "Krizhevsky, Sutskever, Hinton, ImageNet Classification with Deep CNNs, NeurIPS 2012",
        note: "AlexNet 原始论文",
        link: "https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html",
      },
    ],
  },
  {
    id: "vgg",
    title: "VGG：用 3×3 小卷积堆叠出深度",
    takeaway: "VGG 证明了「深度」本身就是有效成分——两层 3×3 卷积的感受野等于一层 5×5，参数却更少、非线性更多。",
    pipeline: ["3×3 卷积 ×2", "Max Pool", "3×3 卷积 ×2", "Max Pool", "全连接 ×2"],
    paragraphs: [
      "VGG 系列把网络深度从 AlexNet 的 8 层提升到 16/19 层，而它的设计约束极其克制：全部卷积核统一为 3×3（当时硬件支持的最小核）、池化统一为 2×2 步长 2、各层通道数按 64→128→256→512 翻倍。3×3 核的堆叠有明确的数学依据：两层 3×3 卷积的感受野等于一层 5×5，三层等于 7×7；但参数从 7×7×C² 降到 3×(3²×C²)，减少近一半，且多了两次非线性变换，表达能力更强。",
      "VGG 的代价是参数量与计算量：VGG-16 有 138M 参数（大部分在全连接层），比 ResNet-50 大近三倍而精度更低。它没有引入任何新机制，其价值在于用控制变量式的实验回答了「深度是否本身有效」——这一答案直接催生了后来的 GoogLeNet 与 ResNet 两条「如何加深」的技术路线。",
      "从教学视角，VGG 是理解卷积网络「感受野计算」的最佳案例：从输入到第 n 层，感受野逐层累加（新感受野 = 旧感受野 + (核大小−1)×之前所有步长之积）。平台的 conv_slide 案例演示了单个 3×3 核的滑动过程，conv3d_receptive 案例可进一步体会多尺度感受野。",
    ],
    figures: [
      {
        src: "/assets/course/ch3/ch3-vgg.jpg",
        caption: "VGG 网络结构：小卷积核堆叠",
        explanation:
          "课件图展示了 VGG-16 的整体结构：五组「卷积 ×2~3 + 池化」，卷积全部为 3×3，通道数在每组间翻倍。右下角常配的感受野示意说明两层 3×3 等价于 5×5 感受野——堆叠带来的不仅是深度，还有更高效的有效感受野。",
      },
    ],
    sources: [
      {
        label: "Simonyan, Zisserman, Very Deep Convolutional Networks for Large-Scale Image Recognition, ICLR 2015",
        note: "VGG 原始论文，含 D/E 两种配置与感受野讨论",
        link: "https://arxiv.org/abs/1409.1556",
      },
    ],
  },
  {
    id: "googlenet",
    title: "GoogLeNet：Inception 多尺度并行结构",
    takeaway: "Inception 模块让网络在同一层并行使用 1×1、3×3、5×5 与池化，「该用多大的核」变成「全都要」。",
    pipeline: ["输入分四路", "1×1 卷积降维", "3×3 / 5×5 卷积", "3×3 最大池化", "拼接输出"],
    paragraphs: [
      "VGG 之外，「加深」还有另一条路：让每一层自己选择合适的感受野。GoogLeNet 的 Inception 模块在同一输入上并行运行 1×1 卷积、3×3 卷积、5×5 卷积与 3×3 最大池化，把四路输出在通道维拼接。1×1 卷积是模块的工程关键——它在 3×3/5×5 卷积前先做通道压缩（如 256 通道压到 64），使得多尺度并行不致于参数爆炸；这个「瓶颈层」思想后来被 ResNet、MobileNet 等广泛继承。",
      "GoogLeNet 用 22 层达到约 6.7M 参数（VGG 的 1/20），另有三个辅助分类器在中层输出损失，缓解深层网络的梯度消失——虽然后来分析认为辅助损失的作用接近正则化而非梯度通路。Inception v2/v3 进一步把 5×5 拆成两个 3×3、把 n×n 拆成 1×n 与 n×1 的非对称卷积，持续用「结构改造换计算效率」。",
      "Inception 的启示是：当无法通过先验确定最优超参数时，可以设计让网络「并行尝试、拼接融合」的结构。这一思想在今天的多分支架构（如 HRNet、BiFPN）中随处可见。",
    ],
    sources: [
      {
        label: "Szegedy et al., Going Deeper with Convolutions, CVPR 2015",
        note: "GoogLeNet / Inception v1 原始论文",
        link: "https://arxiv.org/abs/1404.5997",
      },
      {
        label: "Szegedy et al., Rethinking the Inception Architecture, CVPR 2016",
        note: "Inception v2/v3 的结构改进与非对称卷积",
      },
    ],
  },
  {
    id: "resnet",
    title: "ResNet：残差连接解决深度退化",
    takeaway: "ResNet 把「学目标映射」改写成「学相对残差」，让百层网络可以稳定训练——这是深度学习史上引用最多的论文。",
    pipeline: ["输入 x", "卷积块 F(x)", "跳跃连接相加", "ReLU", "输出 F(x)+x"],
    paragraphs: [
      "更深网络的直接堆叠会遇到「退化问题」：56 层普通网络的训练误差反而高于 20 层——这不是过拟合（训练误差也高），而是深层网络的优化困难。ResNet 的解法优雅而深刻：给每个卷积块加一条跳跃连接，让块输出 F(x) 与输入 x 直接相加。此时若最优解是恒等映射，网络只需把 F(x) 学成 0（权重衰减下非常容易），而不必用多层非线性去拟合恒等函数。",
      "残差形式还改变了梯度流：反向传播时梯度可以沿跳跃连接无衰减地传回浅层（∂y/∂x = 1 + ∂F/∂x），百层网络的梯度不再消失。配合 BatchNorm，ResNet-152 可以稳定训练并在 ImageNet 上超越更浅的网络。残差结构后来成为所有深网络的默认组件——Transformer 中的「子层输出 = x + Sublayer(x)」正是 ResNet 思想的直接继承。",
      "ResNet 家族还贡献了瓶颈块（1×1 降维 → 3×3 → 1×1 升维）与残差分支的宽度/深度缩放规则，是「网络宽度、深度、分辨率缩放」研究的起点，EfficientNet 的复合缩放与 ConvNeXt 的现代化改造都以此为参照系。",
    ],
    sources: [
      {
        label: "He et al., Deep Residual Learning for Image Recognition, CVPR 2016",
        note: "ResNet 原始论文，含退化问题分析",
        link: "https://arxiv.org/abs/1512.03385",
      },
      {
        label: "He et al., Identity Mappings in Deep Residual Networks, ECCV 2016",
        note: "分析恒等跳跃连接对梯度流的必要性",
      },
    ],
  },
  {
    id: "modern-backbones",
    title: "当代骨干谱系：ConvNeXt、VMamba 与 DINOv2",
    takeaway: "卷积并未被取代——现代化改造的 CNN、线性复杂度的状态空间模型与自监督预训练共同构成今天的骨干网络版图。",
    pipeline: ["CNN 现代化", "Transformer 全局建模", "状态空间线性建模", "自监督预训练"],
    paragraphs: [
      "ConvNeXt V2 回答了「纯卷积还能走多远」：它把 ResNet 按Transformer 的成功配方现代化（7×7 深度卷积、倒瓶颈层、更少的激活与归一化层），再加上全卷积掩码自编码器（FCMAE）预训练与全局响应归一化（GRN），在 ImageNet 上与 Swin 相当甚至更优。这说明 2012 年以来 CNN 的许多设计并非必要——卷积先验本身仍然优秀。",
      "VMamba 把 2D 特征图用十字扫描模块（SS2D）转成序列交给状态空间模型，实现 O(N) 复杂度的全局建模，补齐了「CNN 局部计算 → Transformer O(N²) 全局计算 → Mamba O(N) 全局计算」的第三条路线；MambaVision 则做 CNN + Mamba + 注意力的混合分层。DINOv2 代表另一条重要维度——预训练方式：用自蒸馏 + 大规模精选数据做自监督预训练，无需标签就能得到可迁移的通用特征，下游小数据任务直接可用。",
      "这些模型与第 2 章的 SwinIR/HAT/MambaIRv2 形成同构对照：骨干网络的三大路线（卷积、注意力、状态空间）在分类与复原两个任务族上平行展开。本章「训练与结果」页面的模型卡给出了各路线的参数量、年份与论文链接，可横向对比。",
    ],
    sources: [
      {
        label: "Woo et al., ConvNeXt V2, CVPR 2023",
        note: "全卷积掩码自编码器预训练的现代化 CNN",
        link: "https://arxiv.org/abs/2301.00808",
      },
      {
        label: "Zhu, Chen, VMamba: Visual State Space Model, NeurIPS 2024",
        note: "十字扫描实现线性复杂度全局建模",
        link: "https://arxiv.org/abs/2401.10166",
      },
      {
        label: "Oquab et al., DINOv2: Learning Robust Visual Features without Supervision, TMLR 2024",
        note: "自监督通用视觉特征",
        link: "https://arxiv.org/abs/2304.07193",
      },
    ],
  },
];
