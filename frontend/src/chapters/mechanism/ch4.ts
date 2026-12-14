import type { MechanismContent } from "./types";

/** 第 4 章 图像语义分割 */
export const ch4Mechanism: MechanismContent = [
  {
    id: "traditional-seg",
    title: "传统分割方法：聚类、边缘、区域与图论",
    takeaway: "深度学习之前的分割方法各自抓住「区域」的一个性质——颜色相似、边界陡变、区域连通——组合使用至今仍是工业前处理的主流。",
    pipeline: ["预处理", "聚类 / 边缘 / 区域 / 图论", "形态学后处理", "区域表示"],
    paragraphs: [
      "聚类方法把像素按特征相似性分组：K-Means 以颜色/位置为特征迭代分配，简单快速但需要指定簇数且语义不明；Mean Shift 沿密度梯度爬坡自动确定簇数；SLIC 以「生成紧凑、贴合边界的超像素」为目标，把像素先聚成几千个小区域再供后续算法使用，大幅降低后续处理的计算量；谱聚类用图拉普拉斯矩阵的特征向量做嵌入，能处理非凸簇但计算昂贵。",
      "边缘方法用梯度定位边界（Roberts、Sobel、Prewitt 一阶算子，Laplace/LOG 二阶算子，Canny 最优边缘检测器），得到的是「线」而非「区域」，需要闭合与填充的后处理；区域方法（区域生长从种子点出发按相似性合并、分裂合并递归拆分）得到完整区域但对种子与阈值敏感。分水岭把灰度图看作地形，从局部极小值「注水」形成区域，过分割问题用标记控制（marker-controlled）解决。",
      "图论方法把分割形式化为能量最小化：Graph Cut 建立像素为节点的图，目标函数 = 数据项（颜色与前景/背景模型的吻合度）+ 平滑项（相邻像素标签差异的惩罚），用最大流/最小割求解全局最优二值分割。用户交互（刷几笔前景/背景）通过数据项进入模型，实现交互式抠图。形态学（腐蚀/膨胀/开/闭）作为所有方法的后处理，用结构元素清理噪点、填补小洞、分离粘连目标。",
    ],
    sources: [
      {
        label: "Boykov, Jolly, Interactive Graph Cuts for Optimal Boundary & Region Segmentation, ICCV 2001",
        note: "交互式图割分割的经典工作",
      },
      {
        label: "Achanta et al., SLIC Superpixels Compared to State-of-the-Art Superpixel Methods, IEEE TPAMI 2012",
        note: "SLIC 超像素及其系统比较",
      },
      { label: "Beucher, Meyer, The Morphological Approach to Segmentation in Image Processing, 1993", note: "标记控制分水岭的经典文献" },
    ],
  },
  {
    id: "fcn",
    title: "FCN：全卷积化是深度分割的起点",
    takeaway: "把分类网络的全连接层换成卷积，网络就能对任意尺寸输入输出逐像素预测——这是所有深度分割网络的共同起点。",
    pipeline: ["分类骨干卷积化", "5 次下采样得语义特征", "上采样恢复分辨率", "跳跃连接融合浅层", "逐像素 softmax"],
    paragraphs: [
      "FCN 的洞察在于：分类网络（VGG/AlexNet）的卷积部分本来就是「滑动特征提取器」，只是全连接层强制输入为固定尺寸。把全连接层替换为 1×1 卷积，网络变成全卷积——输出从「一个类别得分」变成「一张得分图」，每个空间位置对应输入的对应感受野，语义分割问题就此转化为密集逐像素分类。",
      "分辨率恢复是第二个关键问题：骨干网络经 5 次下采样后特征图缩小 32 倍，直接上采样得到的分割边界粗糙。FCN 的方案是跳跃连接（skip connection）：把深层（语义强、分辨率低）特征上采样后与浅层（细节多、语义弱）特征逐元素相加。FCN-32s 只做 32 倍上采样，FCN-16s 融合 pool4 特征，FCN-8s 再融合 pool3，边界质量逐级提升——「深层语义 + 浅层细节」的编解码思想由此确立。",
      "上采样本身用可学习的转置卷积（deconvolution）实现，从数据中学习如何放大特征图。FCN 用 PASCAL VOC 验证了端到端密集预测的可行性，其「卷积化 + 上采样 + 跳跃连接」三件套被 U-Net、DeepLab 等所有后续工作继承。",
    ],
    figures: [
      {
        src: "/assets/course/ch4/ch4-fcn.jpg",
        caption: "FCN：全卷积与上采样恢复分辨率",
        explanation:
          "课件图展示了 FCN 的数据流：图像经卷积化骨干逐级下采样得到低分辨率语义图，转置卷积逐级放大，跳跃连接把浅层细节注入。注意最右侧的输出尺寸与输入一致——分割网络的核心约束就是保持空间对应关系。",
      },
    ],
    formulas: [
      {
        name: "转置卷积输出尺寸",
        expression: "H_out = (H_in − 1)·s − 2p + k",
        latex: "H_{\\text{out}} = (H_{\\text{in}}-1)s - 2p + k",
        note: "k=4、s=2、p=1 时尺寸翻倍，用于恢复特征图分辨率。",
      },
    ],
    sources: [
      {
        label: "Long, Shelhamer, Darrell, Fully Convolutional Networks for Semantic Segmentation, CVPR 2015",
        note: "FCN 原始论文，含三种跳跃配置的消融",
        link: "https://arxiv.org/abs/1411.4038",
      },
    ],
  },
  {
    id: "unet",
    title: "U-Net：对称编解码与小样本分割",
    takeaway: "U-Net 用对称的「收缩路径 + 扩张路径」和逐级跳跃连接，让医学图像分割在几十张标注图上就能训练。",
    pipeline: ["编码器逐级下采样", "瓶颈层", "解码器逐级上采样", "跳跃连接拼接", "输出热图"],
    paragraphs: [
      "U-Net 的结构与 FCN-8s 思想相同但形式更规整：编码器每级两个 3×3 卷积 + 2×2 最大池化（通道翻倍），解码器每级转置卷积上采样 + 两个 3×3 卷积（通道减半），对称形状如字母 U。关键差异在跳跃连接的实现方式——U-Net 把编码器特征与解码器特征在通道维拼接（concatenate）而非逐元素相加，保留了更完整的浅层信息，也为解码器提供了「在哪生成细节」的指引。",
      "U-Net 成功的另一半是训练策略：弹性形变等强数据增强弥补医学标注稀缺（原论文仅 30 张训练图就在 ISBI 细胞分割竞赛夺冠）；加权损失让接触物体的分离边界获得更高权重。这使 U-Net 成为小样本分割的事实标准——几百到几千张标注即可工作，医学影像（器官、细胞、病灶）领域至今仍是主力架构，后续的 nnU-Net 在其上做自动化配置。",
      "从设计哲学看，U-Net 把「语义—细节」的权衡显式化为一条对称流水线：越深语义越强但细节越少，越浅反之；跳跃连接让每一级都同时拿到两种信息，解码器自己学习如何融合。这一思想与特征金字塔（FPN）在检测中的复用完全同源。",
    ],
    sources: [
      {
        label: "Ronneberger, Fischer, Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation, MICCAI 2015",
        note: "U-Net 原始论文",
        link: "https://arxiv.org/abs/1505.04597",
      },
      {
        label: "Isensee et al., nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation, Nature Methods 2021",
        note: "U-Net 的自动化工程化版本",
      },
    ],
  },
  {
    id: "deeplab",
    title: "DeepLab：空洞卷积与 ASPP 的多尺度体系",
    takeaway: "DeepLab 用「不降分辨率的空洞卷积 + 多尺度并行上下文」解决分割中的两个矛盾：分辨率 vs 感受野、大物体 vs 小物体。",
    pipeline: ["骨干（空洞卷积）", "ASPP 多尺度上下文", "上采样对齐", "条件随机场精化（v1/v2）", "输出分割图"],
    paragraphs: [
      "分割网络有个两难：为保住像素级分辨率就不能大幅下采样，但不下采样则感受野不足、深层语义学不好。DeepLab 的答案是空洞卷积（atrous/dilated convolution）：在 3×3 卷积中插入 dilation 间隙，感受野按 dilation 率扩大而参数量不变——dilation=2 的 3×3 核等效 5×5 感受野，dilation=4 等效 9×9。骨干网络最后两级用空洞卷积替代下采样（output_stride 从 32 降到 8/16），既保留分辨率又扩大感受野。",
      "单个 dilation 率只能覆盖一个尺度，DeepLab v2 的 ASPP（Atrous Spatial Pyramid Pooling）并行使用多个 dilation 率（6/12/18）的空洞卷积，分别捕捉近、中、远上下文后拼接，让网络自适应选择感受野；v3 再加入全局池化分支捕获图像级信息；v3+ 用编解码结构恢复边界细节（骨干输出 stride=16，解码时融合低层特征），并用深度可分离卷积降低计算量。",
      "早期 DeepLab 还引入了全连接条件随机场（CRF）后处理：把分割结果作为一元势，用像素颜色相似度与距离构建成对势，推理时让边界贴合颜色边缘、清理孤立误分块。这一步在 v3+ 之后被更强的网络取代，但其「输出后做结构化精化」的思想影响了后续无数工作。",
    ],
    figures: [
      {
        src: "/assets/course/ch4/ch4-deeplab.jpg",
        caption: "DeepLab：空洞卷积与 ASPP 结构",
        explanation:
          "课件图上半部分演示空洞卷积的感受野扩张：同样 3×3 的核，dilation 率越大覆盖范围越大而参数不变；下半部分是 ASPP 模块——多个 dilation 率的空洞卷积 + 全局池化并行处理同一特征图，结果拼接后输出。「多尺度上下文并行」是 DeepLab 系列的核心签名。",
      },
    ],
    sources: [
      {
        label: "Chen et al., DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs, IEEE TPAMI 2018",
        note: "DeepLab v2 期刊版，空洞卷积 + CRF 完整体系",
        link: "https://arxiv.org/abs/1606.00915",
      },
      {
        label: "Chen et al., Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation, ECCV 2018",
        note: "DeepLab v3+，编解码 + ASPP 的最终形态",
        link: "https://arxiv.org/abs/1802.02611",
      },
    ],
  },
  {
    id: "seg-metrics",
    title: "分割的评价与 IoU 家族",
    takeaway: "mIoU 是语义分割的通用货币：逐类计算预测与真值的交并比再平均，天然对类别不平衡敏感。",
    pipeline: ["混淆矩阵统计", "逐类 TP/FP/FN", "逐类 IoU", "类别平均", "mIoU"],
    paragraphs: [
      "对每个类别 c，TP 是「真值与预测都为 c」的像素数，FP 是「真值非 c 但预测为 c」，FN 是「真值为 c 但预测非 c」。单类 IoU = TP/(TP+FP+FN)，分子是预测与真值的交集像素，分母是并集像素。mIoU 对所有类别（含背景）取平均——某个稀有类完全漏检会让该类 IoU 归零，直接拉低 mIoU，因此它比逐像素准确率更诚实地反映密集预测质量。",
      "边界质量常用 Boundary IoU / F 值单独评估（在真值边界附近构造窄带，只统计窄带内的 IoU），因为整体 mIoU 对「边界差 2 像素」几乎不敏感。医学分割还常用 Dice 系数（数值上等于 2×IoU/(1+IoU)，对类别不平衡更稳健）。平台的 kmeans_seg、graph_cut、watershed 交互案例输出的都是同一套指标，便于传统方法与深度方法横向对比。",
    ],
    formulas: [
      {
        name: "平均交并比",
        expression: "mIoU = (1/(K+1)) · Σ(i=0→K) TP_i / (TP_i + FP_i + FN_i)",
        latex: "\\text{mIoU} = \\frac{1}{K+1}\\sum_{i=0}^{K} \\frac{TP_i}{TP_i + FP_i + FN_i}",
        note: "K 为前景类别数，含背景共 K+1 类。",
      },
    ],
    sources: [
      { label: "Wald, Avrahami, Zickler, Bhatia, Rethinking IoU-based Metrics for Semantic Segmentation, 2023", note: "对 IoU 指标体系的重新审视" },
      { label: "Cordts et al., The Cityscapes Dataset for Semantic Urban Scene Understanding, CVPR 2016", note: "mIoU 成为分割标准指标的基准数据集论文" },
    ],
  },
];
