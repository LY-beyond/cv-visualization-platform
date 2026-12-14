import type { DiagramSpec } from "./diagrams";
import type { MechanismFigure } from "./types";

function fig(diagram: DiagramSpec, caption: string, explanation: string, source: string): MechanismFigure {
  return { diagram, caption, explanation, source };
}

/**
 * 无课件图可用的算法专题，补充自绘示意图（说明文字 + 重绘依据）。
 * 键为章节内专题 id，key 与 ch*.ts 中的 section.id 一一对应。
 */
export const diagramFigures: Record<string, MechanismFigure> = {
  // ---------------- 第 1 章 ----------------
  "history-paradigms": fig(
    {
      kind: "timeline",
      axisLabel: "计算机视觉的四个发展阶段（1960s → 至今）",
      items: [
        { label: "萌芽期", sub: "边缘 / 区域 / 几何约束", start: 0 },
        { label: "Marr 框架", sub: "1982 · 三层次表示", start: 0.24, tone: "violet" },
        { label: "手工特征时代", sub: "SIFT / HOG + SVM", start: 0.5 },
        { label: "深度学习", sub: "2012 · AlexNet", start: 0.74, tone: "violet" },
        { label: "基础模型", sub: "ViT / CLIP / VLM", start: 0.94 },
      ],
    },
    "计算机视觉发展史的四阶段时间轴",
    "横轴为时间推进方向，每个节点标注该阶段的核心方法论。注意第三与第四阶段的分界正是 2012 年 AlexNet 夺冠——这是「手工特征」与「表示学习」的分水岭，也解释了为什么平台把传统方法与深度方法并列讲解。",
    "依据 Marr《Vision》(1982) 与 Szeliski《Computer Vision: Algorithms and Applications》2nd ed. 第 1 章发展脉络重绘。",
  ),

  // ---------------- 第 2 章 ----------------
  lbp: fig(
    {
      kind: "matrix",
      rowLabels: ["r0", "r1", "r2"],
      colLabels: ["c0", "c1", "c2"],
      cells: [
        [5, 7, 8],
        [6, 6, 9],
        [4, 5, 7],
      ],
      highlight: ["1-1"],
      footnote: "中心像素阈值化后得到 8 位编码 10110110 = 182",
    },
    "LBP 的 3×3 邻域比较与二进制编码",
    "取出中心像素（高亮格）与 8 邻域逐一比较：大于等于中心记 1、否则记 0，按顺时针把 8 个比特拼成二进制数。整幅图统计这一编码的直方图就是纹理描述——比较结果只依赖相对明暗，因此整体增亮压暗不改变编码。",
    "依据 Ojala, Pietikäinen, Mäenpää, IEEE TPAMI 2002 中的 LBP 邻域编码示意重绘。",
  ),
  hough: fig(
    {
      kind: "matrix",
      rowLabels: ["ρ=20", "ρ=40", "ρ=60", "ρ=80", "ρ=100"],
      colLabels: ["0°", "30°", "60°", "90°", "120°", "150°"],
      cells: [
        [0, 1, 3, 2, 1, 0],
        [1, 2, 6, 4, 2, 1],
        [0, 3, 14, 5, 3, 0],
        [1, 2, 5, 3, 2, 1],
        [0, 1, 2, 1, 1, 0],
      ],
      heat: true,
      highlight: ["2-2"],
      footnote: "投票峰值 (ρ=60, θ=60°) 即图像中最显著的那条直线",
    },
    "Hough 参数空间累加器的投票峰值",
    "每个边缘点在 (ρ, θ) 空间投出一条正弦曲线，共线点的曲线在同一个格子相交。图中颜色越深表示票数越多，峰值格（高亮）反解回图像空间就是检测到的直线。这解释了 Hough 为何对断裂边缘鲁棒——它只统计证据，不要求边缘连通。",
    "依据 Duda & Hart, Communications of the ACM 1972 中的极坐标参数空间投票图重绘。",
  ),
  "frequency-domain": fig(
    {
      kind: "matrix",
      rowLabels: ["u=0", "u=1", "u=2", "u=3", "u=4", "u=5", "u=6", "u=7"],
      colLabels: ["v=0", "v=1", "v=2", "v=3", "v=4", "v=5", "v=6", "v=7"],
      cells: [
        [980, 210, 96, 41, 22, 11, 6, 3],
        [180, 120, 58, 26, 14, 7, 4, 2],
        [88, 54, 32, 17, 9, 5, 3, 2],
        [39, 24, 16, 10, 6, 4, 2, 1],
        [20, 13, 9, 6, 4, 2, 1, 1],
        [10, 7, 5, 3, 2, 1, 1, 0],
        [5, 4, 3, 2, 1, 1, 0, 0],
        [2, 2, 1, 1, 0, 0, 0, 0],
      ],
      heat: true,
      highlight: ["0-0", "0-1", "1-0", "1-1"],
    },
    "DCT 系数矩阵：能量集中在左上角低频区",
    "每个格子是一个频率分量的系数，颜色深浅表示幅值大小。左上角（u、v 都小）是低频——承载整体亮度与轮廓；右下角是高频——承载边缘与纹理。JPEG 与 pHash 都基于同一事实：把右下角大量高频系数量化掉，视觉损失很小。",
    "依据 Wallace, The JPEG Still Picture Compression Standard, IEEE Trans. CE 1992 中 DCT 系数能量分布与 zig-zag 扫描图重绘。",
  ),
  "restoration-frontier": fig(
    {
      kind: "stack",
      rows: [
        { label: "低质图像", sub: "噪声 / 低分辨率 / 压缩伪影" },
        [
          { label: "传统滤波", sub: "均值、双边、BM3D", tone: "slate" },
          { label: "CNN 复原", sub: "SRCNN → RCAN", tone: "brand" },
          { label: "窗口注意力", sub: "SwinIR / HAT", tone: "violet" },
          { label: "状态空间", sub: "MambaIRv2 · O(N)", tone: "emerald" },
        ],
        { label: "重建头与上采样", sub: "任务相关：去噪 / 超分 / 去伪影" },
        { label: "高清输出 + PSNR / SSIM", sub: "同一结构跨任务复用" },
      ],
      footnote: "三条深度路线：局部卷积 → O(N²) 全局注意力 → O(N) 全局状态空间",
    },
    "图像复原的四条技术路线",
    "四条路线从下到上对应「固定算子 → 局部卷积 → 全局注意力 → 线性复杂度全局建模」。SwinIR 与 HAT 用窗口/混合注意力扩大有效感受野，MambaIRv2 用状态空间方程把全局建模压到线性复杂度——这与第 3 章骨干网络的三条路线完全同构。",
    "依据 Liang et al., SwinIR (ICCVW 2021)、Chen et al., HAT (CVPR 2023)、Guo et al., MambaIRv2 (2024) 的网络结构图归纳重绘。",
  ),

  // ---------------- 第 3 章 ----------------
  alexnet: fig(
    {
      kind: "stack",
      rows: [
        { label: "输入 227×227×3" },
        { label: "Conv 11×11 / s4", sub: "96 通道" },
        { label: "MaxPool 3×3 / s2", sub: "27×27×96", tone: "slate" },
        { label: "Conv 5×5", sub: "256 通道" },
        { label: "Conv 3×3 ×3", sub: "384 / 384 / 256", tone: "violet" },
        { label: "FC 4096 + Dropout", sub: "参数量主要集中于此", tone: "amber" },
        { label: "Softmax 1000 类" },
      ],
    },
    "AlexNet 的层堆叠与特征图尺寸变化",
    "从上到下依次是输入、5 个卷积层与 3 个全连接层。注意每过一次卷积或池化，特征图边长减小、通道数增加——「空间换通道」的等价交换是 CNN 的基本节奏；三个全连接层占据了绝大部分参数，也是 Dropout 主要作用的位置。",
    "依据 Krizhevsky, Sutskever, Hinton, NeurIPS 2012 论文 Figure 2 重绘（简化掉双 GPU 分组）。",
  ),
  googlenet: fig(
    {
      kind: "stack",
      rows: [
        { label: "上一层特征图", sub: "256 通道" },
        [
          { label: "1×1 卷积", sub: "通道降维 64", tone: "brand" },
          { label: "1×1 → 3×3", sub: "降维后 3×3", tone: "violet" },
          { label: "1×1 → 5×5", sub: "降维后 5×5", tone: "amber" },
          { label: "3×3 最大池化", sub: "后接 1×1", tone: "slate" },
        ],
        { label: "通道维拼接", sub: "四路输出 concat" },
        { label: "送入下一个 Inception 模块" },
      ],
      footnote: "1×1 卷积先降维，是多尺度并行不致参数爆炸的关键",
    },
    "Inception 模块：四路并行 + 通道拼接",
    "同一输入分四路：1×1、3×3、5×5 与池化，各自经 1×1 瓶颈降维后并行计算，最后在通道维拼接。这样网络在同一层同时拥有多个感受野，不必人工选择「该用多大的核」；而 1×1 降维让四路并行的参数量依然可控。",
    "依据 Szegedy et al., Going Deeper with Convolutions, CVPR 2015 中 Inception 模块图（Figure 2/3）重绘。",
  ),
  resnet: fig(
    {
      kind: "stack",
      rows: [
        { label: "输入 x" },
        { label: "3×3 卷积 + BN + ReLU", tone: "brand" },
        { label: "3×3 卷积 + BN", tone: "brand" },
        { label: "相加后 ReLU", sub: "输出 F(x) + x", tone: "amber" },
        { label: "送入下一残差块" },
      ],
      skips: [{ from: 0, to: 3, label: "恒等映射 x" }],
      footnote: "梯度沿跳跃连接无衰减回传：∂y/∂x = 1 + ∂F/∂x",
    },
    "残差块：主路径学习残差，跳跃连接保留恒等映射",
    "右侧虚线是跳跃连接：输入 x 不经过卷积直接加到块输出上。若最优解是「什么都不做」，网络只需把 F(x) 学成 0（权重衰减下很容易），而不必用多层非线性去拟合恒等函数——这正是百层网络能训练起来的原因。",
    "依据 He et al., Deep Residual Learning for Image Recognition, CVPR 2016 论文 Figure 2 重绘。",
  ),
  "modern-backbones": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像", sub: "224×224×3" },
        [
          { label: "ConvNeXt V2", sub: "7×7 深度卷积 · FCMAE 预训练", tone: "brand" },
          { label: "Swin / ViT", sub: "窗口自注意力 · O(N²)", tone: "violet" },
          { label: "VMamba", sub: "十字扫描状态空间 · O(N)", tone: "emerald" },
        ],
        { label: "全局表示", sub: "池化 / 分类 token", tone: "slate" },
        { label: "分类或下游迁移", sub: "DINOv2 式自监督特征可直接复用", tone: "amber" },
      ],
    },
    "当代骨干的三条路线",
    "同一输入可以由三种范式处理：现代化卷积（局部计算、先验强）、Transformer（全局注意力、复杂度平方）、状态空间模型（全局、线性复杂度）。三者并非替代关系——ConvNeXt V2 证明卷积配方改造后仍具竞争力，DINOv2 则说明预训练方式与架构同等重要。",
    "依据 Woo et al., ConvNeXt V2 (CVPR 2023)、Zhu et al., VMamba (NeurIPS 2024)、Oquab et al., DINOv2 (TMLR 2024) 的结构图归纳重绘。",
  ),

  // ---------------- 第 4 章 ----------------
  "traditional-seg": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像", sub: "颜色 / 梯度 / 空间位置" },
        [
          { label: "聚类", sub: "K-Means · MeanShift · SLIC", tone: "brand" },
          { label: "边缘", sub: "Sobel · LoG · Canny", tone: "violet" },
          { label: "区域", sub: "生长 · 分裂合并 · 分水岭", tone: "emerald" },
          { label: "图论", sub: "Graph Cut 最小割", tone: "amber" },
        ],
        { label: "形态学后处理", sub: "开闭运算去噪 / 补洞", tone: "slate" },
        { label: "区域表示与语义标注" },
      ],
    },
    "传统分割的四类方法及其统一后处理",
    "四类方法分别抓住区域的某个性质：聚类看特征相似、边缘看梯度突变、区域看连通性、图论看全局能量最小。它们输出的都是「区域」而非语义，因此后端通常接形态学清理与人工/规则标注——这也是深度学习端到端分割最直接的优势来源。",
    "依据 Szeliski《Computer Vision》2nd ed. 第 5~6 章对分割方法的分类，以及 Boykov & Jolly (ICCV 2001)、Achanta et al. (TPAMI 2012) 方法图归纳重绘。",
  ),
  unet: fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像", sub: "572×572" },
        { label: "编码：Conv ×2 + Pool", sub: "分辨率减半、通道翻倍", tone: "brand" },
        { label: "编码（更深处）", sub: "语义强、细节弱", tone: "brand" },
        { label: "瓶颈层", sub: "最低分辨率、最强语义", tone: "slate" },
        { label: "解码：上采样 + Conv ×2", sub: "分辨率翻倍、通道减半", tone: "violet" },
        { label: "输出逐像素分割图", sub: "与输入同尺寸", tone: "amber" },
      ],
      skips: [
        { from: 1, to: 4, label: "同尺度拼接" },
        { from: 2, to: 5, label: "同尺度拼接" },
      ],
      footnote: "跳跃连接用 concat 而非相加：保留完整浅层细节",
    },
    "U-Net 的对称编解码与逐级跳跃连接",
    "左列（编码）逐级下采样获得语义，右列（解码）逐级上采样恢复分辨率，两者通过同尺度的跳跃连接拼接。这样解码器的每一级都同时拿到「深层语义」与「浅层细节」，边界定位精度显著提升——医学分割少样本也能训练，靠的就是这套结构与强数据增强。",
    "依据 Ronneberger, Fischer, Brox, U-Net, MICCAI 2015 论文 Figure 1 重绘。",
  ),
  "seg-metrics": fig(
    {
      kind: "matrix",
      rowLabels: ["真值前景", "真值背景"],
      colLabels: ["预测前景", "预测背景"],
      cells: [
        [580, 120],
        [60, 4200],
      ],
      highlight: ["0-0"],
      footnote: "IoU_前景 = TP / (TP + FP + FN) = 580 / (580 + 60 + 120) ≈ 0.76",
    },
    "混淆矩阵与 IoU 的对应关系",
    "对角线上是正确预测（TP、TN），非对角线是两类错误（FP、FN）。前景 IoU 只用「预测前景」与「真值前景」两行两列计算：分子是 TP，分母是两者的并集。注意背景 4200 个像素不会进入前景 IoU——这正是 mIoU 比逐像素准确率更能反映密集预测质量的原因。",
    "依据 COCO / Cityscapes 分割评价协议中对混淆矩阵与 mIoU 的定义绘制。",
  ),

  // ---------------- 第 5 章 ----------------
  "detection-basics": fig(
    {
      kind: "matrix",
      rowLabels: ["r0", "r1", "r2", "r3", "r4", "r5"],
      colLabels: ["c0", "c1", "c2", "c3", "c4", "c5"],
      cells: [
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 3, 2, 2],
        [0, 1, 1, 3, 2, 2],
        [0, 0, 3, 3, 1, 2],
        [0, 2, 3, 1, 1, 1],
        [0, 2, 2, 1, 1, 0],
      ],
      highlight: ["1-3", "2-3", "3-2", "3-3", "4-2"],
      footnote: "1 = 仅框 A，2 = 仅框 B，3 = 重叠区；IoU = 5 / (12 + 11 − 5) ≈ 0.28",
    },
    "IoU 的像素级计算：交集与并集",
    "把两个候选框投影到同一张网格上：只属于 A 的格子记 1、只属于 B 的记 2、两者重叠的记 3（高亮）。交集 = 5 格，并集 = A∪B 的 17 格，所以 IoU ≈ 0.28。彩色高亮区就是「分子」，整个覆盖区域就是「分母」——训练时的正负样本划分与 NMS 抑制都依赖这个数值。",
    "依据 PASCAL VOC / COCO 检测评价协议中 IoU 与 NMS 的定义绘制。",
  ),
  "traditional-detection": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像", sub: "多尺度图像金字塔" },
        { label: "积分图", sub: "任意矩形和 O(1)", tone: "slate" },
        { label: "Haar-like 特征", sub: "黑白矩形差，数万候选", tone: "brand" },
        { label: "AdaBoost 强分类器", sub: "挑出少数最有判别力的特征", tone: "violet" },
        { label: "级联漏斗", sub: "前几层快速排除 90%+ 背景窗", tone: "amber" },
        { label: "候选框合并 + NMS", tone: "emerald" },
      ],
      footnote: "级联结构的核心：用廉价特征先做粗筛，昂贵的判定只留给少数窗口",
    },
    "Viola-Jones 的级联检测流水线",
    "自上而下是加速链条：积分图让矩形特征的计算变成 4 次查表；AdaBoost 从数万特征中挑出几十个组成强分类器；级联把强分类器排成漏斗，越靠后的层越复杂但通过的窗口越少。这条「先粗筛、后精判」的思路在今天的工业高速检测中依然常见。",
    "依据 Viola & Jones, Robust Real-Time Face Detection, IJCV 2004 中的积分图、Haar 特征与级联结构图重绘。",
  ),
  detr: fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像", sub: "经 CNN 骨干得到特征图" },
        { label: "Transformer 编码器", sub: "全局自注意力建模上下文" },
        [
          { label: "对象查询 1", sub: "可学习向量", tone: "brand" },
          { label: "对象查询 2", sub: "可学习向量", tone: "violet" },
          { label: "… 查询 N", sub: "N = 100", tone: "amber" },
        ],
        { label: "Transformer 解码器", sub: "查询与图像特征交互" },
        { label: "集合预测", sub: "每个查询输出一个框 + 类别 / 无物体" },
      ],
      footnote: "训练用匈牙利算法做一对一匹配，因此天然无重复框、不需要 NMS",
    },
    "DETR：固定数量查询的集合预测",
    "与传统检测器输出「每位置多个锚框」不同，DETR 固定 N 个查询向量，每个查询最终负责（或不负责）一个物体。由于训练时一对一匹配强制「一个物体只由一个查询解释」，推理时不会出现重复框，NMS 这一步被彻底去掉——这是端到端检测的标志。",
    "依据 Carion et al., End-to-End Object Detection with Transformers, ECCV 2020 论文 Figure 1/2 重绘。",
  ),
  "anomaly-detection": fig(
    {
      kind: "stack",
      rows: [
        { label: "良品图像（训练集只有正常样本）" },
        { label: "预训练骨干提局部特征块", sub: "patch-level 特征" },
        { label: "正常样本记忆库", sub: "coreset 采样压缩", tone: "emerald" },
        { label: "推理：每块最近邻检索", sub: "距离 = 异常分数", tone: "amber" },
        { label: "异常热图 + 图像级分数", sub: "阈值判定 OK / NG", tone: "rose" },
      ],
      footnote: "关键思想：不需要缺陷样本，「离正常很远」即异常",
    },
    "PatchCore 式异常检测：记忆库 + 最近邻",
    "训练阶段只用良品图构建特征记忆库，没有任何缺陷标注；推理时把输入图切成特征块，逐个在记忆库中找最近邻，距离大的块就是异常区域。这条路线特别适合工业质检——产线上良品随手可得，缺陷却稀少且形态未知。",
    "依据 Roth et al., Towards Total Recall in Industrial Anomaly Detection (PatchCore), CVPR 2022 论文流程图重绘。",
  ),

  // ---------------- 第 6 章 ----------------
  "recognition-basics": fig(
    {
      kind: "stack",
      rows: [
        { label: "待识别样本", sub: "指纹 / 虹膜 / 人脸" },
        { label: "视觉单元", sub: "细节点 · 虹膜编码 · 嵌入向量", tone: "brand" },
        { label: "语义空间与度量", sub: "欧氏距离 / 余弦 / 海明距离", tone: "violet" },
        [
          { label: "1:1 验证", sub: "FAR / FRR / EER", tone: "emerald" },
          { label: "1:N 辨识", sub: "Rank-1 / CMC", tone: "amber" },
        ],
        { label: "阈值判定与业务决策" },
      ],
      footnote: "1:N 的难度随库规模增长：库里越大，相似 impostor 越多",
    },
    "识别系统的三要素与两种工作模式",
    "任何识别系统都可拆成「视觉单元 → 语义空间 → 决策规则」三段。1:1 只需判断「是不是这个人」，指标是 FAR/FRR；1:N 要在一库模板中检索，指标换成 Rank-1 与 CMC。图中把两种模式并列，是因为它们的特征提取相同、只有决策与评价不同。",
    "依据 Jain, Ross, Prabhakar, An Introduction to Biometric Recognition, IEEE Trans. CSVT 2004 与 ISO/IEC 19795-1 的指标体系绘制。",
  ),
  iris: fig(
    {
      kind: "matrix",
      rowLabels: ["段 0", "段 1", "段 2", "段 3", "段 4", "段 5"],
      colLabels: ["位 0", "位 1", "位 2", "位 3", "位 4", "位 5", "位 6", "位 7"],
      cells: [
        [1, 0, 1, 1, 0, 0, 1, 1],
        [0, 1, 1, 0, 1, 0, 0, 1],
        [1, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0, 1, 1, 0],
        [1, 0, 0, 1, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 1, 1],
      ],
      highlight: ["2-4", "2-5"],
      footnote: "每格为 Gabor 相位编码的 1 位；整幅虹膜约 2048 位（256 字节）",
    },
    "虹膜编码：极坐标展开后的相位比特矩阵",
    "环形虹膜先展开成固定尺寸的极坐标矩形，再用 2D Gabor 滤波器组编码相位，实虚部符号各取 1 位，完成二值化。图中每个格子是一个比特；高亮格代表被眼睑或反光遮挡的位——比对时用加权海明距离把这些位置排除，这是虹膜识别能做到极低误识率的关键细节。",
    "依据 Daugman, High Confidence Visual Recognition of Persons by a Test of Statistical Independence, IEEE TPAMI 1993 与 Daugman 2004 的虹膜编码示意重绘。",
  ),

  // ---------------- 第 6 章+ 动作识别 ----------------
  "action-tasks-data": fig(
    {
      kind: "stack",
      rows: [
        [
          { label: "视觉视频", sub: "UCF101 / Kinetics", tone: "brand" },
          { label: "可穿戴视觉", sub: "第一视角", tone: "violet" },
          { label: "惯性 IMU", sub: "轻量 · 隐私友好", tone: "emerald" },
          { label: "动作捕捉", sub: "3D 骨架 · NTU RGB+D", tone: "amber" },
        ],
        { label: "特征提取", sub: "外观 / 光流 / 传感器时序" },
        { label: "时序建模", sub: "3D 卷积 / 双流 / 图卷积" },
        { label: "动作类别", sub: "UCF101 101 类 · Kinetics 400 类" },
      ],
      footnote: "Kinetics-400 规模大两个数量级，主要用途是大规模预训练",
    },
    "动作识别的四种数据模态与统一处理链路",
    "四种模态进入同一条「特征 → 时序建模 → 分类」链路，差异在于特征形态：视频看外观与光流、IMU 看多轴时序信号、动捕直接拿到 3D 骨架。数据集规模决定用途——UCF101 适合快速验证，Kinetics-400 适合预训练，NTU RGB+D 适合骨骼序列研究。",
    "依据 UCF101、HMDB51、Kinetics (Kay et al. 2017)、NTU RGB+D 数据集论文与官网说明绘制。",
  ),
  "stip-bow": fig(
    {
      kind: "matrix",
      rowLabels: ["帧 t−2", "帧 t−1", "帧 t", "帧 t+1", "帧 t+2"],
      colLabels: ["x=0", "x=1", "x=2", "x=3", "x=4"],
      cells: [
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
      ],
      highlight: ["2-2", "1-2", "3-2", "2-1", "2-3"],
      footnote: "空间与时间同时剧烈变化的位置 = 时空兴趣点（高亮）",
    },
    "时空兴趣点：时间轴上的局部事件采样",
    "把视频看成「帧 × 空间」的三维体，STIP 只在空间梯度与时间梯度都大的位置采样（高亮格）——挥手末端、起跳瞬间这类时空突变处。每个兴趣点用 HOG（长什么样）+ HOF（怎么动）描述，随后进入词袋统计。局限也在此：平缓动作缺乏兴趣点，且直方图丢失先后顺序。",
    "依据 Laptev, On Space-Time Interest Points, ICCV 2005 与 Schüldt et al., ICPR 2004 的时空兴趣点示意重绘。",
  ),
  c3d: fig(
    {
      kind: "stack",
      rows: [
        { label: "输入片段 16×112×112×3", sub: "帧数 × 高 × 宽 × 通道" },
        { label: "3×3×3 三维卷积", sub: "同时覆盖时间与空间", tone: "brand" },
        { label: "3D 池化 ×3", sub: "时空同时下采样", tone: "slate" },
        { label: "时空特征图", sub: "conv5 特征可迁移", tone: "violet" },
        { label: "全连接 + 分类", sub: "参数约 321 MB", tone: "amber" },
      ],
      footnote: "改进方向：I3D 用 2D 预训练权重「膨胀」成 3D，参数减半",
    },
    "C3D：三维卷积核的时空特征学习",
    "与「逐帧 2D 卷积再聚合」不同，3×3×3 的核在时间维上也滑动，因此相邻帧的运动线索直接参与卷积。代价是参数与计算量约为 2D 核的 3 倍，且时间维没有 ImageNet 级别的预训练红利——I3D 用「2D 权重复制膨胀 + Kinetics 微调」缓解了这个问题。",
    "依据 Tran et al., Learning Spatiotemporal Features with 3D Convolutional Networks, ICCV 2015 与 Carreira & Zisserman, I3D, CVPR 2017 的结构图重绘。",
  ),
  "two-stream": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入视频", sub: "连续多帧" },
        [
          { label: "空间流", sub: "单帧 RGB → 场景与物体", tone: "brand" },
          { label: "时间流", sub: "多帧光流 → 运动模式", tone: "violet" },
        ],
        { label: "两支 CNN 分别提特征", sub: "可共享部分卷积层", tone: "slate" },
        { label: "融合", sub: "softmax 平均 / LSTM / 拼接", tone: "amber" },
        { label: "动作类别" },
      ],
      footnote: "代价是光流预计算：TV-L1 每秒只能处理几帧，但样本效率高",
    },
    "双流网络：外观与运动的显式分工",
    "空间流看单帧「有什么」，时间流看光流「怎么动」，两支分别训练后融合。这是 3D 卷积之外最经典的时间建模方案——先验强、小数据也能学好，但依赖预先计算的光流。TSN 进一步把长视频均匀分段采样后共识融合，解决「动作跨整段视频」的问题。",
    "依据 Simonyan & Zisserman, Two-Stream Convolutional Networks, NeurIPS 2014 与 Wang et al., TSN, ECCV 2016 的结构图重绘。",
  ),
  "action-localization": fig(
    {
      kind: "timeline",
      axisLabel: "时间轴（秒）· 候选区间与真值区间的时间 IoU",
      items: [
        { label: "真值动作区间", sub: "tIoU = 1.0", start: 0.34, end: 0.62, tone: "emerald" },
        { label: "提议 1（边界准）", sub: "tIoU ≈ 0.82", start: 0.36, end: 0.6, tone: "brand" },
        { label: "提议 2（偏长）", sub: "tIoU ≈ 0.55", start: 0.18, end: 0.68, tone: "amber" },
        { label: "提议 3（错位）", sub: "tIoU ≈ 0.12", start: 0.7, end: 0.9, tone: "rose" },
      ],
    },
    "时序动作定位：提议区间与真值的时间 IoU",
    "绿色是真值动作区间，三条彩色条是不同质量的候选提议。tIoU 就是目标检测里的 IoU 在时间轴上的版本——交集时长除以并集时长。滑窗、两阶段提议、BSN 自底向上三类方法，差别只在「如何生成这些候选条」；分类与边界回归则决定哪条被留下。",
    "依据 BSN (Lin et al., ECCV 2018) 与 SCNN (Shou et al., TPAMI 2017) 中的提议评价示意重绘。",
  ),
  "pose-driven": fig(
    {
      kind: "stack",
      rows: [
        { label: "视频帧" },
        { label: "人体检测", sub: "逐帧框出所有人", tone: "brand" },
        { label: "关键点提取", sub: "OpenPose / MediaPipe 33 点", tone: "violet" },
        { label: "跨帧跟踪关联", sub: "把同一人的骨架串成序列", tone: "slate" },
        { label: "骨架归一化 + 特征", sub: "关节角度 / 相对躯干幅度", tone: "emerald" },
        { label: "时序分类", sub: "滑窗统计 + 轻量分类器", tone: "amber" },
      ],
      footnote: "骨架路线天然隐私友好：不传输原始画面，只传关节点坐标",
    },
    "姿态驱动的动作识别链路",
    "从检测到关键点，再到跨帧关联与骨架归一化，最后送入时序分类器——这条链路把「外观变化」彻底剥离，模型只关心关节怎么动。代价是依赖姿态估计质量：遮挡或大姿态时关键点抖动会直接传导到动作判断，因此需要置信度过滤与时序平滑。",
    "依据 DeepPose (Toshev & Szegedy, CVPR 2014)、AlphaPose/RMPE (Fang et al., ICCV 2017)、P-CNN (CVPR 2016)、ST-GCN (AAAI 2018) 的方法链路归纳重绘。",
  ),

  // ---------------- 第 7 章 ----------------
  "sot-vs-mot": fig(
    {
      kind: "curve",
      xLabel: "IoU 阈值 t（0 → 1）",
      yLabel: "成功率 SR(t)",
      area: true,
      series: [
        {
          label: "跟踪器 A（AUC 高）",
          tone: "brand",
          points: [
            [0, 1],
            [0.2, 0.93],
            [0.4, 0.82],
            [0.5, 0.74],
            [0.6, 0.62],
            [0.8, 0.34],
            [1, 0],
          ],
        },
        {
          label: "跟踪器 B（AUC 低）",
          tone: "rose",
          points: [
            [0, 1],
            [0.2, 0.82],
            [0.4, 0.63],
            [0.5, 0.52],
            [0.6, 0.4],
            [0.8, 0.18],
            [1, 0],
          ],
        },
      ],
      annotations: [{ x: 0.5, y: 0.74, label: "SR@0.5" }],
      footnote: "AUC = 曲线下面积；两条曲线在 t=0.5 处的差距即常用读数",
    },
    "SOT 的 Success 曲线与 AUC 指标",
    "横轴是 IoU 阈值、纵轴是该阈值下的成功率，曲线整体越靠上、围出的面积越大，跟踪器越好。单点读数 SR@0.5 是常用速查，而 AUC 综合了从宽松到严格的所有阈值。注意 t→1 时两者都归零——没有任何跟踪器能做到每帧 IoU 都接近 1。",
    "依据 Wu, Lim, Yang, Object Tracking Benchmark, IEEE TPAMI 2015 中的 OPE Success Plot 定义重绘。",
  ),
  "generative-tracking": fig(
    {
      kind: "stack",
      rows: [
        { label: "首帧目标区域", sub: "建立表观模型（直方图 / 模板 / 字典）" },
        [
          { label: "MeanShift", sub: "颜色密度爬坡", tone: "brand" },
          { label: "L-K 光流", sub: "角点位移估计", tone: "violet" },
          { label: "稀疏表示", sub: "L1 重构误差", tone: "emerald" },
          { label: "粒子滤波", sub: "贝叶斯后验采样", tone: "amber" },
        ],
        { label: "在候选区域中搜索最佳匹配", sub: "相似度 / 重构误差最小" },
        { label: "更新表观模型", sub: "更新幅度过大 → 漂移", tone: "rose" },
      ],
      footnote: "生成式方法的共同软肋：模型一旦被背景污染，误差会自我累积",
    },
    "生成式跟踪的四种搜索机制",
    "四种方法都建立在「先有目标模型、再找最像的位置」之上：MeanShift 沿颜色密度梯度走、光流估计角点位移、稀疏表示看重构误差、粒子滤波采样后验分布。它们的分歧在「怎么搜」，共同难题在「怎么更新」——更新太激进会被背景污染，太保守又跟不上外观变化。",
    "依据 Comaniciu et al. (TPAMI 2003)、Lucas & Kanade (IJCAI 1981)、Mei & Ling (ICCV 2009) 的方法图归纳重绘。",
  ),
  kcf: fig(
    {
      kind: "stack",
      rows: [
        { label: "目标区域", sub: "HOG / 灰度特征" },
        { label: "循环移位生成密集样本", sub: "一次采样得到全部正负样本", tone: "brand" },
        { label: "岭回归 + 核技巧", sub: "高斯核提升判别性", tone: "violet" },
        { label: "傅里叶域对角化", sub: "循环矩阵求逆 → 逐元素运算", tone: "emerald" },
        { label: "响应图峰值", sub: "FFT 级别速度（数百 FPS）", tone: "amber" },
      ],
      footnote: "核心恒等式：循环矩阵可被 DFT 对角化，训练与检测都变成逐元素乘除",
    },
    "KCF：循环矩阵把训练压到傅里叶域",
    "若按传统判别式跟踪的做法，需要在目标周围密集采样大量正负样本逐个训练——KCF 发现这些样本互为循环移位，构成的循环矩阵能被离散傅里叶矩阵对角化，于是岭回归的求逆化为频域逐元素运算。训练与检测都只需几次 FFT，速度从几十 FPS 提到数百 FPS。",
    "依据 Henriques et al., High-Speed Tracking with Kernelized Correlation Filters, IEEE TPAMI 2015 与 Bolme et al., MOSSE, CVPR 2010 的方法图重绘。",
  ),
  "kalman-filter": fig(
    {
      kind: "loop",
      nodes: [
        { label: "状态预测", sub: "x̂ = F·x，P̂ = F·P·Fᵀ + Q", tone: "brand" },
        { label: "观测输入", sub: "检测框中心与宽高 z", tone: "violet" },
        { label: "计算增益并校正", sub: "K = P̂Hᵀ(H P̂ Hᵀ + R)⁻¹", tone: "amber" },
        { label: "状态更新", sub: "x = x̂ + K(z − Hx̂)", tone: "emerald" },
      ],
      center: "Q 大 → 更敏捷但抖动；R 大 → 更平滑但迟钝",
    },
    "卡尔曼滤波的预测—校正循环",
    "每一帧都在绕这个环走一圈：先用运动模型预测（无观测也能推进，所以短暂遮挡时不丢轨迹），拿到检测观测后计算增益并校正。增益 K 自动权衡「信预测」还是「信观测」——这正是它在 SORT 系列中被用作轨迹维持核心的原因。",
    "依据 Kalman, A New Approach to Linear Filtering and Prediction Problems, ASME 1960 与 Bewley et al., SORT, ICIP 2016 的状态方程重绘。",
  ),
  "deep-sot": fig(
    {
      kind: "stack",
      rows: [
        [
          { label: "模板 z", sub: "首帧目标 127×127", tone: "brand" },
          { label: "搜索区 x", sub: "当前帧 255×255", tone: "violet" },
        ],
        { label: "共享 CNN（孪生分支）", sub: "同一套权重、同一张特征图" },
        { label: "互相关 z ⋆ x", sub: "一次卷积扫完全部候选位置", tone: "emerald" },
        { label: "响应图峰值", sub: "峰值坐标即目标位置", tone: "amber" },
        { label: "在线阶段零更新", sub: "约 86 FPS，用速度换精度", tone: "slate" },
      ],
      footnote: "与 MDNet 的对比：MDNet 逐帧在线训练分类器（~1 FPS），SiamFC 训练通用相似度函数",
    },
    "SiamFC：孪生网络 + 互相关响应",
    "模板与搜索区域分别过同一个 CNN，然后把模板特征当作卷积核在搜索特征上滑一遍（互相关），响应最大的位置就是目标。因为「找目标」= 一次稠密卷积，在线阶段完全不需要更新参数——这是孪生路线速度优势的来源，也带来精度上的取舍。",
    "依据 Bertinetto et al., Fully-Convolutional Siamese Networks for Object Tracking, ECCVW 2016 与 Nam & Han, MDNet, CVPR 2016 的结构图重绘。",
  ),
  "mot-paradigms": fig(
    {
      kind: "matrix",
      rowLabels: ["检测 1", "检测 2", "检测 3", "检测 4", "检测 5"],
      colLabels: ["轨迹 A", "轨迹 B", "轨迹 C", "新建"],
      cells: [
        [0.12, 0.71, 0.63, 0.9],
        [0.68, 0.15, 0.58, 0.9],
        [0.55, 0.61, 0.19, 0.9],
        [0.86, 0.83, 0.79, 0.9],
        [0.74, 0.22, 0.66, 0.9],
      ],
      heat: true,
      highlight: ["0-0", "1-1", "2-2"],
      footnote: "代价 = 1 − IoU（或外观距离）；Pairwise 最优匹配后剩余检测新建轨迹",
    },
    "多目标跟踪的关联代价矩阵",
    "行是当前帧检测、列是已有轨迹，格值是关联代价（越小越可能属于同一目标）。高亮的对角格是匈牙利算法匹配出的结果：检测 1→轨迹 A、检测 2→轨迹 B、检测 3→轨迹 C。最后一行代价都很高，说明检测 5 不属于任何轨迹，应新建——「新建、延用、删除」三种决策都从这张矩阵读出。",
    "依据 SORT (ICIP 2016)、DeepSORT (ICIP 2017) 与 ByteTrack (ECCV 2022) 中的关联代价与匹配流程重绘。",
  ),

  // ---------------- 第 8 章 ----------------
  "stereo-geometry": fig(
    { kind: "geo", mode: "stereo" },
    "双目视差与深度反比关系",
    "左右像面上的同名点存在水平位移 d，深度 Z = f·B/d。图中同一条水平虚线的长度就是视差；点 P 越靠近相机，d 越大。反过来，同样的 d 测量误差在远处会被平方放大——这就是双目在中远距离精度下降的根本原因。",
    "依据 Hartley & Zisserman, Multiple View Geometry, 2nd ed. 第 9 章的双目几何与三角化图示重绘。",
  ),
  "rectification-epipolar": fig(
    { kind: "geo", mode: "epipolar" },
    "对极约束：同名点必在对应极线上",
    "左图中任取一点 p_L，它在右图中的对应点一定落在一条特定直线（极线）上。这条约束把匹配的搜索空间从整幅图压缩到一条线；极线校正后「线」变成「同一水平行」，公式 Z=f·B/d 才能直接用。基础矩阵 F 描述的就是这层约束。",
    "依据 Hartley & Zisserman, Multiple View Geometry, 2nd ed. 第 9~11 章对极几何与极线校正的图示重绘。",
  ),
  "stereo-matching": fig(
    {
      kind: "matrix",
      rowLabels: ["视差 0", "视差 4", "视差 8", "视差 12", "视差 16"],
      colLabels: ["x=20", "x=40", "x=60", "x=80", "x=100"],
      cells: [
        [0.82, 0.79, 0.71, 0.83, 0.8],
        [0.75, 0.28, 0.31, 0.74, 0.77],
        [0.7, 0.66, 0.18, 0.69, 0.72],
        [0.68, 0.63, 0.66, 0.21, 0.7],
        [0.72, 0.69, 0.7, 0.67, 0.19],
      ],
      heat: true,
      highlight: ["2-2", "3-3"],
      footnote: "代价最小处（高亮）即该像素的视差；弱纹理区会整行平坦 → 需要聚合",
    },
    "立体匹配的代价立方体切片",
    "每一行是一个候选视差、每一列是一个像素，格值是匹配代价（如 Census 汉明距离）。竖着看某一列，最暗的格子就是该像素的最佳视差；斜向的暗带说明相邻像素视差连续。白墙这类弱纹理区域整片发灰、没有明显谷底——这正是需要 SGM 沿路径聚合邻居证据的原因。",
    "依据 Hirschmüller, Stereo Processing by Semiglobal Matching and Mutual Information, IEEE TPAMI 2008 与 Middlebury 评测的方法图重绘。",
  ),
  "depth-sensing": fig(
    {
      kind: "stack",
      rows: [
        [
          { label: "被动双目", sub: "视差 · 成本低 · 怕弱纹理", tone: "brand" },
          { label: "结构光", sub: "图案形变 · 近距高精度 · 怕强光", tone: "violet" },
          { label: "ToF", sub: "飞行时间 · 帧率高 · 多径干扰", tone: "emerald" },
          { label: "激光雷达", sub: "厘米级 · 远距 · 稀疏点云", tone: "amber" },
        ],
        { label: "深度 / 点云表示" },
        { label: "多传感器融合", sub: "稠密纹理 + 高置信稀疏深度 + 运动先验" },
      ],
      footnote: "没有全能方案：选择取决于距离、精度、成本与光照条件的三角权衡",
    },
    "四种深度获取方式的工程权衡",
    "四种方案沿着「成本—精度—环境适应性」三角分布：被动双目便宜但怕弱纹理、结构光近距精准但怕阳光、ToF 帧率高但多径干扰、激光雷达最准最远但贵且稀疏。工程上通常组合使用，例如双目 + IMU + 激光雷达的融合方案。",
    "依据 Szeliski《Computer Vision》2nd ed. 深度传感器章节与 KinectFusion (Izadi et al., UIST 2011) 的传感器对比整理绘制。",
  ),

  // ---------------- 第 9 章 ----------------
  "vqa-task": fig(
    {
      kind: "stack",
      rows: [
        [
          { label: "图像", sub: "CNN / ViT 编码", tone: "brand" },
          { label: "问题文本", sub: "LSTM / Transformer 编码", tone: "violet" },
        ],
        { label: "多模态融合", sub: "注意力加权 / 拼接 / 交叉注意力" },
        { label: "答案头", sub: "分类（是否、计数）或解码器（开放式）" },
        { label: "输出答案", sub: "VQA v2 准确率 / WUPS" },
      ],
      footnote: "VQA v2 用配对问题抑制「不看图只猜语言先验」",
    },
    "VQA 的标准四段结构",
    "图像与问题先各自编码，再融合，最后由答案头输出。融合方式决定模型能力上限：早期拼接过 MLP 无法让问题「指示看图位置」，注意力引入后才有质的提升。答案头是分类还是文本解码，对应封闭答案集与传统 VQA、开放问答与 VLM 的分野。",
    "依据 Antol et al., VQA, ICCV 2015 与 Goyal et al., VQA v2, CVPR 2017 的框架图重绘。",
  ),
  "vqa-attention": fig(
    {
      kind: "matrix",
      rowLabels: ["「狗」相关", "「草地」相关", "「飞盘」相关", "「天空」相关"],
      colLabels: ["区域 1", "区域 2", "区域 3", "区域 4", "区域 5", "区域 6"],
      cells: [
        [0.08, 0.52, 0.11, 0.62, 0.05, 0.09],
        [0.14, 0.09, 0.58, 0.07, 0.31, 0.12],
        [0.06, 0.55, 0.08, 0.47, 0.04, 0.07],
        [0.21, 0.05, 0.09, 0.06, 0.24, 0.61],
      ],
      heat: true,
      highlight: ["0-3", "1-2", "2-1"],
      footnote: "行 = 问题中的语义线索，列 = 图像区域；权重越高越「看这里」",
    },
    "问题引导的视觉注意力权重",
    "每一行是一款问题线索在各图像区域上的注意力分布，颜色越深权重越大。高亮格显示：「狗」相关线索集中在区域 4，「草地」集中在区域 3，「飞盘」集中在区域 2——模型确实是「按问题去找区域」，而不是均匀看图。把这张热图叠加回原图就是常见的可解释性可视化。",
    "依据 Yang et al., Stacked Attention Networks for Image Question Answering, CVPR 2016 与 Vaswani et al., Attention Is All You Need, NeurIPS 2017 的注意力定义重绘。",
  ),
  "clip-vit": fig(
    {
      kind: "matrix",
      rowLabels: ["图 1 狗", "图 2 车", "图 3 花"],
      colLabels: ["「狗」", "「车」", "「花」"],
      cells: [
        [0.92, 0.11, 0.08],
        [0.09, 0.88, 0.13],
        [0.07, 0.12, 0.9],
      ],
      heat: true,
      highlight: ["0-0", "1-1", "2-2"],
      footnote: "训练目标：对角线（正确配对）相似度高，其余压低",
    },
    "CLIP 的图文相似度矩阵",
    "行是图像、列是文本，格值是余弦相似度。训练时用批内对比学习把对角线拉高、非对角线压低；训练完成后，零样本分类就是把「所有类别名」写成文本列，取与图像相似度最高的一列。理解这张矩阵就理解了「开放词汇识别」为什么成立。",
    "依据 Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP), ICML 2021 论文 Figure 3 的对比目标示意重绘。",
  ),
  "multimodal-llm": fig(
    {
      kind: "stack",
      rows: [
        [
          { label: "图像", sub: "切成 patch", tone: "brand" },
          { label: "文本问题", sub: "token 化", tone: "violet" },
        ],
        { label: "视觉编码器", sub: "ViT / CLIP 视觉塔（可冻结）" },
        { label: "投影层 / Q-Former", sub: "把视觉特征翻译成「语言 token」", tone: "emerald" },
        { label: "语言模型", sub: "视觉 token 与文本 token 拼接后自回归", tone: "amber" },
        { label: "开放式文本回答" },
      ],
      footnote: "关键：视觉编码器与 LLM 都可以冻结，只训练中间的投影层",
    },
    "多模态大模型：视觉接入语言的三段式",
    "图像经视觉编码器变成特征，再由投影层（或 Q-Former）翻译成语言模型能读的 token，最后与文本 token 拼接送入 LLM 自回归生成。训练成本低的关键是两端都可冻结，只训中间那一小段——BLIP-2 与 LLaVA 的差别主要就在这段「翻译层」的复杂度与训练数据。",
    "依据 Li et al., BLIP-2, ICML 2023 与 Liu et al., LLaVA-1.5, CVPR 2024 的架构图重绘。",
  ),

  // ---------------- 第 10 章 ----------------
  "pose-paradigms": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像", sub: "任意人数" },
        [
          { label: "自顶向下", sub: "检测人体 → 逐人估关键点", tone: "brand" },
          { label: "自底向上", sub: "全图预测关键点 → 分组", tone: "violet" },
        ],
        { label: "关键点坐标 + 置信度", sub: "17 个 COCO 关键点" },
        { label: "骨架连接与后处理", sub: "置信度过滤 / 时序平滑", tone: "amber" },
      ],
      footnote: "计算量：自顶向下随人数线性增长；自底向上与人数基本无关",
    },
    "姿态估计的两种计算分工",
    "自顶向下先检测人再逐人估点，精度高但耗时随人数增长；自底向上一次预测所有点再分组，速度快但分组容易出错。图中把两条路线并列，指出它们的输入输出相同、只有「检测与姿态的先后顺序」不同——这就是选型时的核心权衡。",
    "依据 OpenPose (Cao et al., TPAMI 2019) 与 HRNet (Sun et al., TPAMI 2020) 的方法框架重绘。",
  ),
  "heatmap-regression": fig(
    {
      kind: "matrix",
      rowLabels: ["y=0", "y=1", "y=2", "y=3", "y=4", "y=5", "y=6"],
      colLabels: ["x=0", "x=1", "x=2", "x=3", "x=4", "x=5", "x=6"],
      cells: [
        [0, 0, 0.02, 0.05, 0.02, 0, 0],
        [0, 0.05, 0.28, 0.52, 0.28, 0.05, 0],
        [0.02, 0.28, 0.78, 0.96, 0.78, 0.28, 0.02],
        [0.05, 0.52, 0.96, 1, 0.96, 0.52, 0.05],
        [0.02, 0.28, 0.78, 0.96, 0.78, 0.28, 0.02],
        [0, 0.05, 0.28, 0.52, 0.28, 0.05, 0],
        [0, 0, 0.02, 0.05, 0.02, 0, 0],
      ],
      heat: true,
      highlight: ["3-3"],
      footnote: "峰值格 = 关键点位置；σ 控制「多确定才算确定」",
    },
    "关键点热图：以真值为中心的高斯分布",
    "每个关键点对应一张这样的热图，真值位置放置高斯核，网络用逐像素回归学习。相比直接回归坐标，热图保留了「不确定性」——峰值越尖说明模型越确信，还能容忍标注的轻微误差。峰值格（高亮）解码回坐标就是最终预测。",
    "依据 Newell et al., Stacked Hourglass Networks, ECCV 2016 与 Xiao et al., Simple Baselines, ECCV 2018 的热图表示重绘。",
  ),
  "pose-decode-metrics": fig(
    {
      kind: "curve",
      xLabel: "热图上的像素位置",
      yLabel: "响应值",
      series: [
        {
          label: "1D 热图剖面",
          tone: "brand",
          points: [
            [0, 0.05],
            [0.15, 0.12],
            [0.3, 0.38],
            [0.44, 0.82],
            [0.5, 0.95],
            [0.56, 0.84],
            [0.7, 0.4],
            [0.85, 0.13],
            [1, 0.04],
          ],
        },
      ],
      annotations: [{ x: 0.5, y: 0.95, label: "峰值（格点）" }],
      footnote: "亚像素修正：在峰值邻域拟合高斯/抛物线，把定位精度提到 1 像素以内",
    },
    "热图峰值与亚像素解码",
    "把热图沿一行切开就是这条曲线，最高点对应的格点就是预测坐标。直接取整会带来最多半个步长的误差；DARK 式方法对峰值邻域拟合高斯（或抛物线），用拟合中心代替格点，从而把坐标精度提升到亚像素级——零额外推理开销，平均涨 1~2 个 AP。",
    "依据 Zhang et al., Distribution-Aware Coordinate Representation for Human Pose Estimation (DARK), CVPR 2020 的解码示意重绘。",
  ),
  "pose-realtime": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入 192×192", sub: "MoveNet Lightning", tone: "brand" },
        { label: "轻量骨干", sub: "MobileNetV3 级联", tone: "violet" },
        { label: "17 张低分辨率热图", sub: "每关键点一张", tone: "emerald" },
        { label: "亚像素解码", sub: "峰值 + 置信度", tone: "amber" },
        { label: "浏览器实时骨架渲染", sub: "50+ FPS（笔记本 CPU/GPU）", tone: "slate" },
      ],
      footnote: "精度向速度让路的典型工程选择；复杂遮挡弱于服务器端 HRNet",
    },
    "MoveNet 式浏览器实时姿态链路",
    "输入尺寸压到 192×192、骨干用轻量 MobileNet 变体、热图分辨率也刻意做低，换来的是任意笔记本都能实时推理。代价明确：密集人群与复杂遮挡下精度不如 HRNet 系；工程上用置信度过滤与时序平滑弥补。",
    "依据 TensorFlow MoveNet 模型说明与 MediaPipe Pose 方案文档绘制。",
  ),

  // ---------------- 第 11 章 ----------------
  "ae-vae": fig(
    {
      kind: "stack",
      rows: [
        { label: "输入图像 x" },
        { label: "编码器 Encoder", sub: "卷积下采样", tone: "brand" },
        [
          { label: "均值 μ", sub: "潜变量分布中心", tone: "violet" },
          { label: "方差 σ", sub: "潜变量分布宽度", tone: "violet" },
        ],
        { label: "重参数化采样", sub: "z = μ + σ ⊙ ε，ε ~ N(0, I)", tone: "emerald" },
        { label: "解码器 Decoder", sub: "上采样重建", tone: "amber" },
        { label: "重建图像 x̂", sub: "损失 = 重建项 + KL 正则" },
      ],
      footnote: "KL 把 z 拉向标准正态 → 采样任意 z 都能解码出合理图像",
    },
    "VAE 的编码—采样—解码结构",
    "与普通自编码器的唯一区别在中间两行：编码器输出的是分布参数（μ、σ），潜变量靠重参数化技巧采样得到，并加 KL 正则把分布拉向标准正态。正因如此，VAE 才能「从噪声采样并生成」——普通 AE 的潜空间没有这个性质。",
    "依据 Kingma & Welling, Auto-Encoding Variational Bayes, ICLR 2014 论文 Figure 1 与重参数化示意重绘。",
  ),
  gan: fig(
    {
      kind: "loop",
      nodes: [
        { label: "生成器 G", sub: "从 z 造假样本", tone: "brand" },
        { label: "判别器 D", sub: "分辨真假并打分", tone: "violet" },
        { label: "损失计算", sub: "交叉熵 / 非饱和损失", tone: "amber" },
        { label: "交替更新参数", sub: "G 与 D 轮流优化", tone: "emerald" },
      ],
      center: "平衡点：D 处处输出 ≈ 0.5，G 分布等于数据分布",
    },
    "GAN 的对抗训练闭环",
    "G 造假 → D 鉴定 → 算损失 → 交替更新，构成一个不断循环的双人博弈。注意两边是「轮流」更新而不是同时：训练动力学比目标函数更关键，强弱失衡会导致梯度消失（D 太强）或学不到信号（D 太弱）。",
    "依据 Goodfellow et al., Generative Adversarial Nets, NeurIPS 2014 论文 Figure 1 与极小极大目标重绘。",
  ),
  dcgan: fig(
    {
      kind: "stack",
      rows: [
        { label: "潜变量 z", sub: "100 维均匀/正态噪声", tone: "slate" },
        { label: "全连接投影 → 4×4×1024", sub: "重塑为特征图" },
        { label: "转置卷积 5×5 / s2", sub: "8×8×512 + BN + ReLU", tone: "brand" },
        { label: "转置卷积 5×5 / s2", sub: "16×16×256", tone: "brand" },
        { label: "转置卷积 5×5 / s2", sub: "32×32×128", tone: "violet" },
        { label: "转置卷积 5×5 / s2", sub: "64×64×3 + Tanh", tone: "amber" },
      ],
      footnote: "四条架构约定：转置卷积上采样、BN、ReLU/LeakyReLU、去掉全连接",
    },
    "DCGAN 生成器的逐级上采样",
    "从 100 维噪声出发，每层转置卷积把特征图边长翻倍、通道减半，最终得到 64×64 的 RGB 图像。DCGAN 的贡献就是把这套「转置卷积 + BN + 激活」的约定固定下来，让 GAN 训练第一次稳定可复现——右侧的参数是当时的标准配置。",
    "依据 Radford, Metz, Chintala, DCGAN, ICLR 2016 论文 Figure 1（生成器结构）重绘。",
  ),
  "mode-collapse": fig(
    {
      kind: "scatter",
      xLabel: "生成样本的特征空间投影（示意）",
      clusters: [
        {
          label: "真实分布：3 个模式",
          tone: "brand",
          points: [
            [0.16, 0.66],
            [0.22, 0.74],
            [0.12, 0.58],
            [0.5, 0.28],
            [0.56, 0.36],
            [0.44, 0.22],
            [0.8, 0.7],
            [0.86, 0.62],
            [0.76, 0.76],
          ],
        },
        {
          label: "生成样本：挤在一个模式",
          marker: "cross",
          points: [
            [0.17, 0.68],
            [0.2, 0.71],
            [0.14, 0.63],
            [0.22, 0.66],
          ],
        },
      ],
    },
    "模式坍塌：生成分布塌缩到单一模式",
    "蓝点是真实数据在特征空间的三个簇（例如三类物体），红叉是生成样本——它们全挤在左上那个簇里，另外两个模式完全没有被覆盖。这就是模式坍塌：G 一旦找到能骗过 D 的子分布，优化梯度就会不断把它往那里推，多样性随之消失。",
    "依据 Salimans et al., Improved Techniques for Training GANs, NeurIPS 2016 与 Arjovsky et al., WGAN, ICML 2017 中对模式坍塌的分析绘制。",
  ),
  diffusion: fig(
    {
      kind: "timeline",
      axisLabel: "扩散步数：前向加噪（左→右）与反向去噪（右→左）",
      items: [
        { label: "x₀", sub: "清晰图像", start: 0, tone: "emerald" },
        { label: "x_{T/4}", sub: "轻微噪声", start: 0.28, tone: "brand" },
        { label: "x_{T/2}", sub: "结构仍可辨", start: 0.52, tone: "violet" },
        { label: "x_{3T/4}", sub: "接近纯噪声", start: 0.76, tone: "amber" },
        { label: "x_T", sub: "纯高斯噪声", start: 0.96, tone: "rose" },
      ],
      footnote: "训练目标：网络预测每步加入的噪声 ε；采样从 x_T 迭代去噪回到 x_0",
    },
    "扩散模型的前向加噪与反向去噪",
    "前向过程是固定的：逐步加噪，几百到上千步后变成纯噪声；反向过程训练一个网络预测「这一步加了什么噪声」，推理时从纯噪声出发逐步减去预测噪声。步数多导致采样慢，这正是 DDIM、蒸馏与潜空间扩散（Stable Diffusion）要解决的问题。",
    "依据 Ho, Jain, Abbeel, DDPM, NeurIPS 2020 与 Rombach et al., Latent Diffusion, CVPR 2022 的加噪/去噪流程重绘。",
  ),
};
