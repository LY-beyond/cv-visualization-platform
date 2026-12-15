/**
 * 案例教学元信息：原理、核心公式、建议尝试与常见误区。
 * 放在前端维护，不改后端 schema；未配置的案例展示通用提示。
 * latex 为可选 KaTeX 表达式，缺失时回退 formula 文本。
 */

export interface CaseGuidance {
  principle: string;
  formula?: string;
  latex?: string;
  hints: string[];
  pitfalls?: string[];
}

const generic: CaseGuidance = {
  principle: "调整左侧参数后观察结果变化，把参数与指标、图像对应起来理解算法行为。",
  hints: ["先使用默认参数运行一次，记录基准结果。", "每次只改变一个参数，对比结果差异。"],
  pitfalls: ["同时改动多个参数会难以判断变化来源。"],
};

export const caseGuidance: Record<string, CaseGuidance> = {
  // 第 1 章
  timeline: {
    principle: "计算机视觉经历了从几何约束、手工特征到端到端深度学习的演进，每个阶段都对应算力与数据条件的变化。",
    hints: ["按年代顺序浏览，重点记住每个阶段的代表方法与瓶颈。"],
  },
  method_compare: {
    principle: "传统方法依赖人工设计特征与浅层分类器，深度方法通过数据驱动学习多层特征表示。",
    hints: ["对照数据需求、算力依赖与可解释性三个维度理解取舍。"],
  },
  application_gallery: {
    principle: "同一套视觉任务（分类、检测、分割、识别）在不同行业呈现不同的工程形态。",
    hints: ["先判断应用属于哪类任务，再回忆对应的经典方法与评价指标。"],
  },

  // 第 2 章
  channel_viewer: {
    principle: "图像在计算机中以通道矩阵存储；灰度化按人眼敏感度对 RGB 加权，HSV 则把颜色拆成色调、饱和度与明度。",
    formula: "Gray = 0.299·R + 0.587·G + 0.114·B",
    latex: "\\text{Gray} = 0.299R + 0.587G + 0.114B",
    hints: ["切换到灰度图，观察绿色通道权重最大带来的亮度差异。", "对比 H/S/V 通道，理解颜色与亮度的解耦。"],
    pitfalls: ["把灰度图当成简单平均，会低估绿色通道的贡献。"],
  },
  lbp_demo: {
    principle: "LBP 比较中心像素与 8 邻域的明暗关系，编码为 8 位二进制数，对整体光照变化较鲁棒。",
    formula: "LBP = Σ(p=0→7) s(g_p − g_c)·2^p",
    latex: "\\text{LBP} = \\sum_{p=0}^{7} s(g_p - g_c)\\cdot 2^p",
    hints: ["减小网格步长可以看到更多局部纹理编码。", "观察平坦区域的 LBP 编码是否接近全 0 或全 1。"],
    pitfalls: ["LBP 不具备旋转不变性，旋转后编码会明显变化。"],
  },
  sift_demo: {
    principle: "SIFT 在尺度空间寻找极值点，确定关键点位置、尺度与主方向，再生成 128 维梯度方向描述符。",
    formula: "D(x) = L(x, σ) − L(x, kσ)",
    latex: "D(x,\\sigma) = L(x,\\sigma) - L(x,k\\sigma)",
    hints: ["调大关键点上限，观察纹理丰富区域的关键点密度。"],
    pitfalls: ["关键点数量不是越多越好，弱纹理区域容易产生不稳定点。"],
  },
  hog_demo: {
    principle: "HOG 统计局部 cell 内的梯度方向直方图，再按 block 归一化，得到对光照与局部形变较鲁棒的特征。",
    formula: "|∇I| = √(Gx² + Gy²)，θ = arctan(Gy / Gx)",
    latex: "|\\nabla I| = \\sqrt{G_x^2 + G_y^2},\\quad \\theta = \\arctan(G_y/G_x)",
    hints: ["增大 cell 尺寸会降低空间分辨率但提升统计稳定性。", "方向分箱数越多，方向描述越细但特征维度越高。"],
    pitfalls: ["HOG 本身不编码颜色信息，对颜色差异不敏感。"],
  },
  conv_slide: {
    principle: "卷积核在图像上滑动，对窗口内像素加权求和，提取边缘、纹理等局部模式。",
    formula: "y[i,j] = Σ_u Σ_v w[u,v]·x[i+u, j+v] + b",
    latex: "y[i,j] = \\sum_u \\sum_v w[u,v]\\,x[i+u,j+v] + b",
    hints: ["对比 Sobel 横向与纵向核的输出，理解梯度方向。", "增大步长观察输出尺寸如何缩小。"],
    pitfalls: ["卷积核未翻转与严格数学卷积存在差异，但深度学习中的卷积通常指互相关。"],
  },
  pooling_demo: {
    principle: "池化对窗口内像素做最大值或平均值下采样，降低分辨率并增强平移鲁棒性。",
    formula: "O = ⌊(W − K) / S⌋ + 1",
    latex: "O = \\left\\lfloor \\frac{W-K}{S} \\right\\rfloor + 1",
    hints: ["对比最大池化与平均池化的输出差异。", "窗口增大后观察细节丢失情况。"],
    pitfalls: ["池化会丢失空间细节，过度下采样不利于小目标分割。"],
  },

  // 第 2 章实例：图像拼接
  feature_matching: {
    principle: "在两幅重叠图像上提取特征点并计算描述符距离，距离最小的点对作为候选匹配。",
    formula: "match = argmin_j ||d_i − d'_j||",
    latex: "\\text{match}(i) = \\arg\\min_j \\lVert d_i - d'_j \\rVert",
    hints: ["对比 SIFT 与 ORB 的匹配数量与正确率。", "增大匹配数量上限，观察误匹配是否增多。"],
    pitfalls: ["描述符距离小不等于几何一致，需要后续 RANSAC 筛选。"],
  },
  ransac_filter: {
    principle: "RANSAC 反复随机采样最小点集估计单应矩阵，用误差阈值统计内点，保留内点最多的模型。",
    formula: "||H·p_i − p'_i|| ≤ ε 时判为内点",
    latex: "\\lVert H p_i - p'_i \\rVert \\le \\varepsilon",
    hints: ["减小误差阈值，观察内点数量与估计稳定性。", "增大迭代次数，提高找到正确模型的概率。"],
    pitfalls: ["阈值过小会导致内点不足，过大则把误匹配也纳入模型。"],
  },
  transform_demo: {
    principle: "用齐次坐标矩阵描述平移、旋转与缩放，把几何变换统一为矩阵乘法。",
    formula: "[x'; y'; 1] = [[a, b, tx], [c, d, ty], [0, 0, 1]] · [x; y; 1]",
    latex: "\\begin{bmatrix} x' \\\\ y' \\\\ 1 \\end{bmatrix} = \\begin{bmatrix} a & b & t_x \\\\ c & d & t_y \\\\ 0 & 0 & 1 \\end{bmatrix} \\begin{bmatrix} x \\\\ y \\\\ 1 \\end{bmatrix}",
    hints: ["先只平移，再叠加旋转，观察变换顺序的影响。"],
    pitfalls: ["矩阵乘法不可交换，先旋转后平移与先平移后旋转结果不同。"],
  },
  stitch_preview: {
    principle: "按估计的单应矩阵把图像变换到同一坐标系，再在重叠区域做权重融合，得到全景图。",
    hints: ["观察重叠区域是否存在接缝或鬼影。", "结合 RANSAC 内点数量判断配准质量。"],
    pitfalls: ["重叠区域过小或无纹理时，单应估计容易失败。"],
  },
  harris_corners: {
    principle: "Harris 用结构张量描述窗口内梯度分布：两个方向都变化大时是角点，只有一个方向大是边缘，都小是平坦区域。",
    formula: "R = det(M) − k·trace(M)²,  M = [[Sxx, Sxy],[Sxy, Syy]]",
    latex: "R = \\det(M) - k\\,\\operatorname{trace}(M)^2,\\quad M = \\begin{bmatrix}S_{xx}&S_{xy}\\\\S_{xy}&S_{yy}\\end{bmatrix}",
    hints: ["逐步播放：梯度 → 二阶矩 → 结构张量 → 响应 R → 阈值 → NMS。", "调大阈值会减少候选但保留更强角点；调大 NMS 半径会让点更稀疏。", "对比响应热力图，注意边缘区域 R 常为负。"],
    pitfalls: ["k 不是越大越好，常用 0.04~0.06；过大易把边缘误判为角点。", "阈值是相对 max(R) 的比例，换图后绝对值没有可比性。"],
  },
  fast_corners: {
    principle: "FAST 检查候选中心周围半径 3 的 16 个圆周点，若存在连续 N 个都明显亮于或暗于中心，则判定为角点，再按评分做 NMS。",
    formula: "∃ contiguous N : |P_i − C| > t",
    latex: "\\exists\\,\\text{contiguous } N:\\ |P_i - C| > t",
    hints: ["看 16 点圆周响应图：红/蓝点分别表示更亮/更暗，高亮段为满足连续条件的点。", "提高灰度阈值会减少角点但更稳定；连续点数 N 从 9 增到 12 会更严格。", "对比 Harris：FAST 不计算结构张量，耗时明显更低。"],
    pitfalls: ["FAST 不做亚像素精化，定位精度低于 Harris/Shi-Tomasi。", "圆周半径变化会改变比较位置，半径过小容易受噪声影响。"],
  },

  // 第 3 章
  bow_animation: {
    principle: "BoW 先用局部特征聚类构造视觉词典，再把图像量化为词典直方图，最后交给分类器。",
    formula: "hist[k] = #(desc → cluster k) / #desc",
    latex: "\\text{hist}[k] = \\frac{\\#\\{\\text{desc} \\to k\\}}{\\#\\text{desc}}",
    hints: ["逐步播放，观察词典构造与直方图量化的对应关系。", "增大词典规模，观察表达力与计算量的变化。"],
    pitfalls: ["直方图表示丢失空间信息，同类不同布局的图像可能难以区分。"],
  },
  model_compare: {
    principle: "在同一数据集上比较不同模型的准确率、参数量与混淆矩阵，理解容量与性能的权衡。",
    formula: "Top-1 Acc = 正确分类样本数 / 总样本数",
    latex: "\\text{Acc} = \\frac{\\#\\text{correct}}{N}",
    hints: ["先比较准确率，再看参数量与推理开销。", "查看混淆矩阵中最低召回类别。"],
    pitfalls: ["只看总体准确率会掩盖类别不平衡问题。"],
  },
  training_curve: {
    principle: "训练曲线反映损失与准确率随 epoch 的变化，用于判断收敛、过拟合与欠拟合。",
    formula: "L = −Σ y_k·log(p_k)",
    latex: "L = -\\sum_k y_k \\log p_k",
    hints: ["观察训练与验证曲线是否出现分叉。", "结合学习率判断震荡或收敛过慢。", "参数预设只改变示意曲线的形态并说明适用条件，不承诺任何效果数值；双路并排按「每路 + 差值」两级统计对比。"],
    pitfalls: ["验证集过小会导致曲线抖动，不应据此过早下结论。", "预设面板给出的是形态示意：真实收益必须用你自己的训练任务验证。"],
  },
  temporal_action_localization: {
    principle: "动作识别给整段视频打标签，动作定位要回答动作何时发生；滑动窗口、两阶段候选区间与自底向上（BSN）是三种主流定位范式。",
    formula: "IoU = |P∩G| / |P∪G|",
    latex: "\\mathrm{IoU} = \\frac{|P \\cap G|}{|P \\cup G|}",
    hints: ["对比三种范式生成的候选数量与重叠程度。", "调高能量阈值观察漏检，调低观察候选爆炸。", "自底向上用运动强度一阶差分打开始/结束分，峰配对生成候选。"],
    pitfalls: ["滑动窗口候选大量重叠，直接当结果会重复计数。", "词袋与能量阈值都丢失时序结构，真实系统需要边界修正与分类复核。"],
  },
  conv3d_receptive: {
    principle: "2D 帧级卷积逐帧独立、时间感受野恒为 1，时序只能靠 Pooling；C3D 的 3×3×3 核在卷积内部建模帧间关系，感受野随层数线性增长。",
    formula: "RF = 1 + L·(k−1)",
    latex: "\\mathrm{RF} = 1 + L(k-1)",
    hints: ["层数增加时对比 2D 与 3D 的时间感受野差距。", "同一 (cin, cout) 下 3D 核参数是 2D 核的 kT 倍。", "C3D 输入张量 16×112×112×3。"],
    pitfalls: ["3D 卷积参数量大（C3D 321MB 超过 ResNet-152），不适合移动端。", "感受野大不等于效果好，双流法用光流补充运动信息也是一种取舍。"],
  },
  stip_bow_lab: {
    principle:
      "STIP 在空间梯度与时间梯度同时显著的位置采样，HOG 描述局部外观、HOF 描述运动方向；K-Means 把描述子聚成视觉词表，统计词频得到直方图——但直方图丢掉了时间维度。",
    formula: "response = |∇I| · |∂I/∂t|",
    latex: "r = \\lVert \\nabla I \\rVert \\cdot \\left| \\partial I / \\partial t \\right|",
    hints: [
      "调低阈值观察兴趣点变密、词袋直方图更平滑；调高则只剩强事件。",
      "词表大小 k 增大后直方图变稀疏，k 过小会把不同动作压到同一个词。",
      "切换「先慢后快 / 先快后慢」：帧集合完全相同、顺序对调，词袋直方图余弦相似度仍在 0.9 以上。",
    ],
    pitfalls: [
      "视频为确定性合成信号，响应值真实计算，但 HOF 方向由 u ≈ −I_t/I_x 近似，不是完整光流。",
      "词袋相似度高不代表动作相同——正是丢失时序的后果，工业系统需叠加时间金字塔或 3D 卷积。",
    ],
  },
  action_lab7_panel: {
    principle:
      "本面板汇总实验七的真实测量：处理速度、I3D Top-5、Farneback 光流、Deep SORT 轨迹与关节点滤波抖动，并展示「姿态 → 动作」的驱动链路。",
    hints: [
      "先看 FPS 对比：同一章的不同范式在速度上可差 20 倍以上（AlphaPose 15.9 vs OpenPose 0.71）。",
      "I3D 的 softmax 分数是单次判断，不能当数据集准确率；400 类之外的动作会被强行归类。",
      "光流峰值以 CSV 为准（44.96），报告正文 17.6 只是帧 300 的采样点。",
      "unique_track_ids 不等于人数：遮挡超过 max_age 会换新 ID。",
    ],
    pitfalls: [
      "所有数字来自报告与原始输出文件，面板不做重新推理，调整参数不会改变数值。",
      "COCO-17 与 BODY_25 是不同标注体系，点数多不代表精度高。",
    ],
  },
  sot_metric_lab: {
    principle: "SOT 评测用 Success（IoU 超阈值帧占比）与 AUC（Success 曲线下面积），Precision 是中心位置误差 CLE 小于 20px 的帧占比，不是分类精确率。",
    formula: "SR(t) = #{IoU ≥ t}/N，AUC = ∫₀¹ SR(t)dt",
    latex: "\\mathrm{SR}(t) = \\frac{\\{\\mathrm{IoU} \\ge t\\}}{N},\\quad \\mathrm{AUC} = \\int_0^1 \\mathrm{SR}(t)\\,dt",
    hints: ["遮挡期间预测误差逐帧累积，结束后重新捕获。", "增大噪声或漂移，观察 Success 曲线右侧塌陷与 AUC 下降。", "CLE 只看中心点，所以 Precision@20px 通常高于 SR@0.5。"],
    pitfalls: ["轨迹是确定性仿真，指标公式真实但数据非真实跟踪结果。", "OTB 的 Precision 与分类任务的精确率同名不同义。"],
  },
  confusion_gallery: {
    principle: "混淆矩阵按真实类别与预测类别统计样本数，错误样例帮助定位模型的具体失败模式。",
    hints: ["先看对角线亮度，再看非对角线的集中区域。", "结合错误样图判断是数据问题还是模型问题。"],
    pitfalls: ["类别样本数差异大时，计数矩阵不如归一化矩阵直观。"],
  },
  feature_embedding: {
    principle: "把高维分类特征降维到二维并着色，观察同类是否聚拢、异类是否分离。",
    formula: "t-SNE：最小化高维与低维相似度分布的 KL 散度",
    latex: "KL(P \\Vert Q) = \\sum_{i\\ne j} p_{ij} \\log \\frac{p_{ij}}{q_{ij}}",
    hints: ["对比 t-SNE 与 PCA 的分布形态。", "观察类别簇之间是否存在明显重叠。"],
    pitfalls: ["t-SNE 的簇间距离不具严格物理意义，不能直接比较簇的远近。"],
  },
  cnn_structure: {
    principle: "CNN 通过卷积、激活与池化逐层提取特征，感受野随深度增加而扩大。",
    formula: "O = ⌊(W − K + 2P) / S⌋ + 1",
    latex: "O = \\left\\lfloor \\frac{W - K + 2P}{S} \\right\\rfloor + 1",
    hints: ["逐层查看特征图尺寸与通道数的变化。"],
    pitfalls: ["只看网络深度而忽略感受野与下采样倍数，容易误判特征表达能力。"],
  },
  cnn_learning: {
    principle: "前向传播逐层计算卷积、激活与池化的特征响应，Softmax 输出类别概率；反向传播沿链路回传误差并更新权重，训练就是这两个过程反复交替。",
    formula: "w ← w − η·∂L/∂w，L = −Σ y_k log p_k",
    latex: "w \\leftarrow w - \\eta\\frac{\\partial L}{\\partial w},\\quad L=-\\sum_k y_k\\log p_k",
    hints: [
      "先在左侧手写一个数字，观察各层特征图从边缘逐步变成笔画片段。",
      "切到前向/反向传播并播放，注意高亮层与底部步骤卡是否同步。",
      "点击 3D 舞台中的任意层，查看该层形状、公式与当前激活统计。",
      "打开训练轨迹并对比学习率，理解收敛过慢与震荡发散的区别。",
    ],
    pitfalls: [
      "池化后的特征图分辨率减半，但通道数不变，不要误以为信息被完全丢弃。",
      "反向传播回传的是误差梯度而非原始像素，梯度条不表示输入图像。",
      "手写识别结果依赖笔画位置与粗细，画得过小或过偏会导致置信度下降。",
    ],
  },
  conv_gradient_lab: {
    principle: "反向传播把输出误差沿计算图逐层回传：卷积核梯度 dK 由输入与上游梯度做相关得到，输入梯度 dX 由卷积核与上游梯度做卷积得到，重叠区域会累加（scatter-add）；参数按学习率沿负梯度更新。",
    formula: "dK += X·dZ，dX += K·dZ，K ← K − η·dK",
    latex: "dK \\mathrel{+}= X\\cdot dZ,\\quad dX \\mathrel{+}= K\\cdot dZ,\\quad K \\leftarrow K - \\eta\\, dK",
    hints: ["切到反向模式播放，盯住 dX 中心格：它被 4 个输出共享，梯度累加 4 次，数值明显更大。", "对比 dK 与 dX：两者都是累加结果，但 dK 用输入、dX 用卷积核。", "更新模式只改 K 和 b；dX 只用于继续向前一层传播，不是可学习参数。"],
    pitfalls: ["dX 不是输入图像本身，而是损失对输入的梯度，不要把热力当成像素重建。", "scatter-add 的重叠累加是 dK/dX 数值偏大的原因，不是实现错误。"],
  },

  // 第 4 章
  kmeans_seg: {
    principle: "K-Means 把像素颜色向量聚成 K 类，迭代更新簇心直至收敛，用簇标签生成分割结果。",
    formula: "J = Σ_k Σ(x∈C_k) ||x − μ_k||²",
    latex: "J = \\sum_{k=1}^{K} \\sum_{x \\in C_k} \\lVert x - \\mu_k \\rVert^2",
    hints: ["K 取 2~4 时观察主要色块是否完整。", "增大迭代轮数，观察相邻帧是否趋于稳定。"],
    pitfalls: ["K 过大导致区域碎片化，K 过小会把不同目标合并。"],
  },
  graph_cut: {
    principle: "图割把像素建成图：源点 S 代表前景、汇点 T 代表背景，像素与 S/T 的边权为颜色数据项，相邻像素间的边权为平滑项 λ；最小割即为能量最小的二值分割。",
    formula: "E = Σ D_p(l_p) + λ Σ V_{p,q}(l_p, l_q)，割 = 断开的边",
    latex: "E = \\sum_p D_p(l_p) + \\lambda \\sum_{(p,q)} V_{p,q}(l_p, l_q)",
    hints: ["调大 λ，分割边界更平滑、更倾向大块区域；调小则更贴合颜色细节。", "在 3D 特征空间里看：绿色点为 S 侧（前景）、灰色为 T 侧（背景）、红色为割线。"],
    pitfalls: ["λ 过大可能把不同颜色的相邻区域强行合并，过小则易受噪声影响产生碎片。", "种子位置决定数据项基准，种子选错会整段分错。"],
  },
  watershed: {
    principle: "把梯度幅值看作地形高度，从局部极小开始浸没：水从不同极小汇涨起，相遇处筑起大坝，形成汇水盆地与山脊（分水岭）。",
    formula: "label(p) = min{ label(q) : q∈N(p), g(q)≤g(p) }，多源相遇为山脊",
    latex: "L(p) \\leftarrow \\min\\{ L(q): q \\in N(p),\\ g(q) \\le g(p) \\}",
    hints: ["盆地数量反映纹理细碎程度：纹理越丰富，盆地越多。", "山脊（黑色）是不同盆地的分界，即候选区域边界。"],
    pitfalls: ["梯度噪声会产生大量伪极小，导致过度分割（盆地碎片），通常先做高斯平滑或标记控制。"],
  },
  canny_steps: {
    principle: "Canny 依次做高斯平滑、梯度计算、非极大值抑制与双阈值边缘连接，得到单像素宽边缘。",
    formula: "|∇I| = √(Gx² + Gy²)，θ = arctan(Gy / Gx)",
    latex: "|\\nabla I| = \\sqrt{G_x^2 + G_y^2}",
    hints: ["低阈值降低会保留更多弱边缘与噪声。", "高阈值与低阈值比例失衡时边缘容易断裂。"],
    pitfalls: ["σ 过大会抹掉细节，过小则抑制不了噪声。"],
  },
  hough_transform: {
    principle: "Hough 变换让每个边缘点在参数空间为所有可能方向投票，共线点在同一 (ρ, θ) 单元累积高票，抑制邻近重复峰后反投影得到直线。",
    formula: "ρ = x cosθ + y sinθ，A(ρ, θ) += 1",
    latex: "\\rho = x\\cos\\theta + y\\sin\\theta,\\quad A(\\rho,\\theta) \\mathrel{+}= 1",
    hints: ["先在“边缘”视图确认边缘连续，再切到“累加器”找亮斑。", "提高峰值最小投票比例会减少直线数量，但能压掉短边噪声。", "ρ/θ 抑制半径过小会出现同一条直线的多个近似峰。"],
    pitfalls: ["累加器横轴是 θ、纵轴是 ρ，亮斑不是图像中的位置。", "边缘断裂时同一条直线可能被拆成多个峰值。"],
  },
  frequency_lab: {
    principle: "DFT/FFT 把图像分解为不同频率的正弦分量，低频对应整体亮度与缓变区域，高频对应边缘与纹理；DCT 把能量集中到低频系数，小波则把图像拆成近似与方向细节。",
    formula: "F(u,v) = Σx Σy f(x,y)·e^(−j2π(ux/M+vy/N))；C = α(u)α(v) ΣΣ f·cos…；LL/LH/HL/HH 为 2×2 和差",
    latex: "F(u,v)=\\sum_x\\sum_y f(x,y)e^{-j2\\pi(ux/M+vy/N)}",
    hints: [
      "先看 DFT 幅度谱：低频在中心，亮点方向与图像纹理方向垂直。",
      "增大低通截止半径，观察重建图如何从模糊逐渐恢复细节。",
      "切到 DCT 降低保留比例，比较能量损失与细节丢失；再切到 DWT 查看四个子带。",
    ],
    pitfalls: [
      "谱图用 log(1+|F|) 只是为了显示，不能直接用于比较频带能量；统计应使用原始功率 r²+i²。",
      "低频还是高频的划分依赖归一化半径定义，不同实现的比例不可直接横比。",
      "Haar 单层分解的子带尺寸是原图一半，不是原图分辨率。",
    ],
  },
  perceptual_hash: {
    principle: "感知哈希先把图像缩成 32×32 灰度并做 DCT，只保留左上角 8×8 低频系数；用除 DC 外的系数中值做阈值，逐系数比较得到 64 bit 指纹，再用汉明距离判断两幅画面是否近似相同。",
    formula: "bits[i] = 1[C[i] > median(C[1..63])]，distance = Σ bits_A[i] ⊕ bits_B[i]",
    latex: "d_{H}(a,b)=\\sum_{i=0}^{63} a_i \\oplus b_i",
    hints: [
      "先比较「A 的轻微变化」与另一个场景：前者距离明显更小，说明低频只保留结构。",
      "把阈值调到 16 以上，观察不同场景也会被判成同一画面——这就是门控过松。",
      "切到纯色背景：几乎所有系数接近零，指纹退化，距离不再有区分度。",
    ],
    pitfalls: [
      "DC 分量代表整体亮度，直接参与中值会让阈值被亮度支配，标准做法是排除 DC 再取中值。",
      "阈值是场景相关参数：画面越复杂容差越大；任何跳过率都只能标注为当前输入的实测值。",
      "pHash 只回答「像不像」，不能替代目标检测或内容理解；长期运行还需定时刷新参考帧防止漂移。",
    ],
  },
  realtime_detect: {
    principle: "实时检测的瓶颈常在调度而不是模型：客户端坚持「上一帧没返回就不再发」，服务端返回后强制最小间隔，迟到的帧直接丢弃而不是排队，因此延迟恒定、队列长度始终为 0。",
    formula: "drop = 1[inFlight=1] ∨ 1[now − lastResponse < Δt_min]",
    latex: "\\text{dispatch} = \\neg\\text{inFlight} \\land (t - t_{\\text{last}} \\ge \\Delta t_{\\min})",
    hints: [
      "把单帧耗时拉到 300 ms 以上，观察处理帧率下降、丢弃率上升，但延迟不会累积。",
      "把最小间隔调到 0，处理频率只受推理耗时限制；再调大间隔，吞吐进一步下降。",
      "全部指标都来自本地 60 帧滑动窗口与累计计数，可以对照「在途 / 最小间隔」两类丢弃原因。",
      "可切换「打开摄像头」用本机画面做真实输入：框由相邻帧差分 + 网格连通域算出（运动区域，非模型推理），背压与丢帧逻辑不变。",
    ],
    pitfalls: [
      "排队并不会让结果更准，只会让画面越来越旧；实时场景通常应丢旧帧。",
      "演示里的检测框来自合成场景与模拟时延，不是模型推理结果，不能用来评估精度。",
      "把模拟时延当成真实性能会误导：换设备、换模型后延迟分布完全不同。",
    ],
  },
  morphology_ops: {
    principle: "腐蚀取结构元素覆盖邻域的最小值、膨胀取最大值；开运算先腐蚀后膨胀去噪点，闭运算先膨胀后腐蚀补孔洞。",
    formula: "(A⊖B)(z)=min A(z+b)，(A⊕B)(z)=max A(z−b)",
    latex: "(A\\ominus B)(z)=\\min_{b\\in B} A(z+b),\\quad (A\\oplus B)(z)=\\max_{b\\in B} A(z-b)",
    hints: ["在“开运算”下增大结构元素，孤立噪点先消失，随后细线断开。", "闭运算适合修补目标内部的小孔洞，但也会粘连相邻目标。", "椭圆/十字结构元素对斜向边缘的保留效果不同。"],
    pitfalls: ["结构元素越大，细节丢失越明显；边界外按背景处理，贴边目标会被裁剪。", "二值阈值与反相设置会直接颠倒前景/背景，先确认二值输入符合预期。"],
  },
  threshold_compare: {
    principle: "阈值分割把灰度高于阈值的像素判为前景；固定阈值、双峰法、迭代法与自适应法适应不同光照条件。",
    formula: "g(x) = 255 if f(x) > T else 0",
    latex: "g(x) = \\begin{cases} 255 & f(x) > T \\\\ 0 & \\text{otherwise} \\end{cases}",
    hints: ["先把固定阈值移到双峰之间，再对比其他方法。"],
    pitfalls: ["全局阈值在光照不均时容易失效，应改用自适应阈值。"],
  },
  slic_demo: {
    principle: "SLIC 在颜色与 xy 空间中做局部 K-Means，生成大小均匀、边界贴合的超像素。",
    formula: "d = √((ΔLab)² + (m/S)²·(Δxy)²)",
    latex: "d = \\sqrt{(\\Delta L_{ab})^2 + \\left(\\frac{m}{S}\\right)^2 (\\Delta xy)^2}",
    hints: ["增大超像素数量，观察边界贴合度。", "增大紧凑度，观察超像素是否更规则。"],
    pitfalls: ["超像素不是语义分割结果，仍需后续聚类或分类。"],
  },
  seg_structure: {
    principle: "FCN 用全卷积与上采样恢复分辨率；U-Net 通过编码器-解码器与同层跳连融合细节。",
    hints: ["重点观察跳跃连接如何把浅层细节送入解码器。"],
    pitfalls: ["上采样不等于恢复原始细节，缺失的跳连会造成边界模糊。"],
  },
  mask_overlay: {
    principle: "把分割掩码按类别着色并以一定透明度叠加到原图，便于检查边界与漏检。",
    formula: "out = (1 − α)·img + α·color(mask)",
    latex: "\\text{out} = (1-\\alpha)\\,\\text{img} + \\alpha\\,\\text{color}(\\text{mask})",
    hints: ["调整透明度，观察掩码边界与目标轮廓是否吻合。"],
    pitfalls: ["透明度过高会掩盖原图细节，过低则看不清掩码。"],
  },

  // 第 5 章
  box_format: {
    principle: "边界框有 xyxy 与 xywh 两种常见表示，xywh 以中心点与宽高描述框。",
    formula: "cx = (x1 + x2)/2，cy = (y1 + y2)/2，w = x2 − x1，h = y2 − y1",
    latex: "c_x = \\frac{x_1+x_2}{2},\\quad w = x_2 - x_1",
    hints: ["切换格式，观察同一框的数值如何换算。"],
    pitfalls: ["x/y 表示左上角还是中心点，需与具体框架约定对齐。"],
  },
  iou_calc: {
    principle: "IoU 用交集面积除以并集面积衡量两个框的重叠程度，是检测评价与 NMS 的基础。",
    formula: "IoU = area(A ∩ B) / area(A ∪ B)",
    latex: "\\text{IoU} = \\frac{|A \\cap B|}{|A \\cup B|}",
    hints: ["让两个框部分重叠，观察 IoU 从 0 增大的过程。"],
    pitfalls: ["IoU 对目标尺度不敏感，小目标轻微偏移就会显著下降。"],
  },
  nms_steps: {
    principle: "NMS 按置信度排序，保留最高分框并抑制与其 IoU 超过阈值的同类框。",
    formula: "若 IoU(box, kept) > T 则抑制 box",
    latex: "\\text{keep}(b) = \\text{IoU}(b, b_{\\text{kept}}) \\le T",
    hints: ["降低 IoU 阈值会抑制更多重叠框。", "观察同类密集目标是否被误抑制。"],
    pitfalls: ["阈值过高导致重复框残留，过低会误删相邻目标。"],
  },
  two_stage_flow: {
    principle: "两阶段检测先生成候选区域，再对每个区域做分类与框回归，精度高但速度较慢。",
    hints: ["按流程顺序观察候选区域如何被筛选与精修。"],
    pitfalls: ["候选区域质量直接决定最终精度，RPN 阈值很关键。"],
  },
  yolo_grid: {
    principle: "YOLO 把图像划分为网格，每个网格直接回归边界框与类别置信度，实现单阶段检测。",
    formula: "confidence = Pr(object) × IoU(pred, truth)",
    latex: "\\text{conf} = \\Pr(\\text{object}) \\times \\text{IoU}_{\\text{pred}}^{\\text{truth}}",
    hints: ["减小网格尺寸，观察定位精度与召回的变化。"],
    pitfalls: ["网格过粗时密集小目标容易落在同一格而漏检。"],
  },
  detect_overlay: {
    principle: "检测器输出候选框与类别得分，经置信度过滤与非极大值抑制后绘制到原图。",
    formula: "keep = {b | score(b) ≥ conf}，再做 NMS(IoU ≤ T)",
    latex: "\\text{keep} = \\{b \\mid s(b) \\ge \\tau_{\\text{conf}}\\}",
    hints: ["降低置信度阈值，观察低分框与误检是否增多。", "提高 NMS IoU 阈值，观察重复框是否残留。"],
    pitfalls: ["阈值过低会引入大量误检，过高会漏掉遮挡目标。"],
  },

  // 第 6 章
  recognition_modes: {
    principle: "识别分为注册、1:1 验证与 1:N 辨识；验证比较距离阈值，辨识取最近邻并判定是否通过阈值。",
    formula: "accept = d(probe, gallery) ≤ T",
    latex: "\\text{accept} = d(x_{\\text{probe}}, x_{\\text{gallery}}) \\le T",
    hints: ["对比验证与辨识的判定逻辑差异。"],
    pitfalls: ["1:N 辨识中库规模增大会提高误接受概率。"],
  },
  biometric_compare: {
    principle: "指纹、虹膜、人脸等生物特征在可采集性、唯一性、稳定性与安全性上各有取舍。",
    hints: ["从四个维度横向比较，形成选择依据。"],
  },
  iris_norm: {
    principle: "虹膜呈环形，需按极坐标展开为固定尺寸矩形，消除瞳孔缩放带来的形变。",
    formula: "I(r,θ) → I_norm(x, y), r ∈ [r_pupil, r_iris]",
    latex: "I(r,\\theta) \\to I_{\\text{norm}}(x,y)",
    hints: ["调整瞳孔半径，观察展开图的上下边界变化。"],
    pitfalls: ["内外圆定位不准会引入大量睫毛与眼睑噪声。"],
  },
  face_embedding: {
    principle: "人脸识别把图像映射到嵌入空间，同类距离小、异类距离大，Triplet 与角度间隔损失强化这一性质。",
    formula: "L = max(0, ||f(a) − f(p)||² − ||f(a) − f(n)||² + margin)",
    latex: "L = \\max(0, \\lVert f(a)-f(p)\\rVert^2 - \\lVert f(a)-f(n)\\rVert^2 + m)",
    hints: ["观察同类簇是否聚拢、异类簇是否分离。"],
    pitfalls: ["嵌入空间的可视化受降维方法影响，不能直接当作真实距离。"],
  },
  face_align: {
    principle: "依据双眼、鼻尖与嘴角五个关键点做相似变换，把人脸对齐到标准姿态，减少姿态差异。",
    hints: ["观察对齐前后关键点位置与图像姿态变化。", "可点「打开摄像头」后抓拍一帧：后端用 Viola–Jones 检测真实人脸，眼睛优先用 Haar 检测，鼻与嘴角按人脸框比例估计。"],
    pitfalls: ["关键点检测失败时，硬对齐会引入更大形变。", "摄像头路径的鼻/嘴是关键点近似而非深度模型输出，画面无人脸时会明确报错，不会凭空生成关键点。"],
  },
  distance_match: {
    principle: "匹配判定依赖距离阈值：阈值越小越严格，误接受少但可能拒真。",
    formula: "accept if d ≤ T",
    latex: "\\text{accept} \\iff d \\le T",
    hints: ["调整阈值，观察接受与拒绝的分界变化。"],
    pitfalls: ["单一全局阈值难以同时满足所有个体的类内差异。", "库默认阈值（如 face_recognition 的 0.6）是经验值，换模型、换人群或换采集条件后必须重新标定。"],
  },

  // 第 4~5 章 浏览器端推理
  onnx_segment: {
    principle: "在浏览器内用 ONNX Runtime 运行分割模型：图像先缩放到固定尺寸并归一化，模型逐像素输出类别，取最大值得到掩码后按调色板叠加。",
    formula: "label(p) = argmax_c logits[c, p]",
    latex: "\\text{label}(p) = \\arg\\max_c \\text{logits}[c,p]",
    hints: ["先观察默认示例图的分割结果，再上传自己的图像。", "模型文件缺失时会自动回退到后端示例结果。"],
    pitfalls: ["输入尺寸与归一化参数必须与模型训练时一致，否则输出会明显偏移。"],
  },
  onnx_detect: {
    principle: "检测模型输出候选框、类别得分与位置偏移，经置信度过滤和 NMS 后映射回原图坐标。",
    formula: "keep = NMS(score ≥ τ_conf, IoU ≤ τ_nms)",
    latex: "\\text{keep} = \\text{NMS}\\left(\\{b \\mid s(b) \\ge \\tau_{\\text{conf}}\\},\\, \\tau_{\\text{nms}}\\right)",
    hints: ["降低置信度阈值观察低分框是否增多。", "提高 NMS 阈值观察重叠目标是否被误抑制。"],
    pitfalls: ["letterbox 填充比例换算出错时，框会整体偏移。"],
  },

  // 第 7~9 章
  tracking_kalman: {
    principle: "卡尔曼滤波用匀速运动模型预测下一帧状态，再用观测值校正预测，得到平滑且稳定的轨迹。",
    formula: "x_k = x̂_k + K(z_k − H·x̂_k)",
    latex: "x_k = \\hat{x}_k + K(z_k - H\\hat{x}_k)",
    hints: ["增大观测噪声会削弱校正强度，轨迹更平滑但滞后。", "对比预测轨迹与观测点的偏差，理解增益的作用。"],
    pitfalls: ["运动模型与实际运动不符时，预测误差会持续累积。"],
  },
  stereo_depth: {
    principle: "校正后的双目图像中，同名点只在水平方向存在视差，深度与视差成反比。",
    formula: "Z = f·B / d",
    latex: "Z = \\frac{fB}{d}",
    hints: ["调整基线或焦距，观察同一视差对应的深度变化。", "注意远距离处深度误差被显著放大。"],
    pitfalls: ["视差为 0 或过小时无法求深度，远距离区域通常缺失。"],
  },
  block_matching: {
    principle: "块匹配在同一极线上滑动窗口，用 SAD/SSD/NCC 计算块代价并 WTA 取最优视差；SGBM 在半全局代价聚合后加入唯一性检验与左右一致性，再统一用 Z=fB/d 换算深度。",
    formula: "C(x,y,d) = Σ|I_L(x+u,y+v) − I_R(x+u−d,y+v)|，Z = fB / d",
    latex: "C(x,y,d)=\\sum_{(u,v)\\in W}\\lvert I_L(x+u,y+v)-I_R(x+u-d,y+v)\\rvert,\\quad Z=\\frac{fB}{d}",
    hints: [
      "先保持垂直错位为 0，对比块匹配与 SGBM 的视差图连续性与有效占比。",
      "把右图垂直错位调到 2~4 px，观察有效像素与 MAE 如何退化，理解极线校正的必要性。",
      "SGBM 下调整唯一性阈值：阈值越高，重复纹理区域越容易被判为无效。",
      "块匹配模式下探针代价曲线的谷底应对应视差图在该位置的颜色；SGBM 模式改为有效视差分布直方图。",
    ],
    pitfalls: [
      "真实双目必须已校正，否则同名点存在垂直位移，一维搜索失效；右图垂直错位滑块就是用来演示这一点的。",
      "SGBM 的视差范围会向上取整到 16 的倍数，指标中的范围是实际搜索上界。",
      "真实输入没有真值，视差 MAE 与深度误差不可计算；深度只由你填写的焦距/基线决定。",
    ],
  },
  projection_matrix: {
    principle: "投影矩阵 P = K[R|t] 把世界点依次经过外参旋转平移、内参缩放平移与齐次除法映射为像素坐标；K 只负责相机到像素网格，[R|t] 只负责坐标系变换。",
    formula: "s·[u,v,1]ᵀ = K[R|t]·[Xw,Yw,Zw,1]ᵀ = P·Xw",
    latex: "s\\begin{bmatrix}u\\\\v\\\\1\\end{bmatrix}=\\mathbf K\\begin{bmatrix}\\mathbf R&\\mathbf t\\end{bmatrix}\\mathbf X_w=\\mathbf P\\mathbf X_w",
    hints: [
      "调 yaw 观察 Xc 与 Zc 同时变化，投影点并不只是水平移动。",
      "增大 tz 让点整体变远，像点通常向主点收缩。",
      "分别改变 fx、fy，确认 K 只改变像素尺度，不改变三维几何关系。",
    ],
    pitfalls: [
      "外参 [R|t] 与位姿（相机在世界中的位置/朝向）互为逆变换，符号或转置写反会让投影整体偏移。",
      "齐次坐标必须除以第三分量才得到像素；直接使用 K[R|t]X 的前两项会得到缩放错误的坐标。",
      "Zc ≤ 0 的点位于相机后方，不能参与透视除法。",
    ],
  },
  essential_pose: {
    principle: "本质矩阵 E = [t]×R 编码标定相机的相对旋转与平移方向；对 E 做 SVD 得到四组候选 (R,t)，再用三角化点必须位于两个相机前方的手性检验选出唯一解。",
    formula: "x'ᵀ E x = 0，E = [t]×R",
    latex: "x'^\\top E x = 0,\\quad E=[t]_{\\times}R",
    hints: [
      "观察四组候选位姿的编号与手性检验结果，只有一组能让三角化点同时落在两相机前方。",
      "增大匹配噪声，观察 E 的估计与重投影误差如何变化。",
      "真实图像输入未标定时只能得到相对位姿方向，平移尺度不可恢复。",
    ],
    pitfalls: [
      "E 只给出平移方向，绝对尺度需要额外信息（基线或已知距离）。",
      "纯旋转或匹配点近共面时位姿分解退化，四组候选难以区分。",
      "真实图像未标定时显示的位姿是相对/未标定结果，不应解释为米制平移。",
    ],
  },
  epipolar_geometry: {
    principle: "对极几何描述两视图间的投影约束：左图一点 x 对应右图的一条极线 l' = Fx，匹配点必落在该极线上；基础矩阵 F 编码两相机的相对位姿与内参。",
    formula: "x'ᵀ F x = 0，l' = F x",
    latex: "x'^\\top F x = 0,\\quad l' = F x",
    hints: ["点击左图任意点，观察右图同时出现的极线：真实匹配点应在该线上。", "改变基线长度，极线斜率与交点（极点）位置会变化；基线为 0 时极线退化。"],
    pitfalls: ["基础矩阵仅由图像对应点估计，不直接给出尺度；纯旋转会导致 F 退化。"],
  },
  triangulation: {
    principle: "已知两相机投影矩阵 P、P' 和一对匹配点 x↔x'，用三角化（线性 DLT 或几何最小化）求 3D 点 X，使它在两视图的重投影最接近观测。",
    formula: "X = argmin ||x − PX||² + ||x' − P'X||²",
    latex: "\\hat{X} = \\arg\\min_X \\lVert x - PX \\rVert^2 + \\lVert x' - P'X \\rVert^2",
    hints: ["拖动滑块改变基线或焦距，观察 3D 点深度与重投影误差的变化。", "基线越长，三角化交会角越大、深度估计越稳定；但重叠区域减小。", "真实图像模式会调用后端 ORB/SIFT 流水线，点云版本可切换并导出 CSV/PLY。"],
    pitfalls: ["交会角过小（基线太短或点太远）时三角化病态，深度误差被显著放大。", "真实图像模式下焦距是显式假设，点云只有相对尺度，不提供真值误差或 EPE。"],
  },
  optical_flow_lk: {
    principle: "Lucas-Kanade 假设局部窗口内光流恒定，用最小二乘求解每个点的速度 (u,v)；通过金字塔先在粗层估计大位移，再逐层细化，突破单窗口位移上限。",
    formula: "AᵀA·Δv = Aᵀ(−I_t),  迭代直到 |Δv| < ε",
    latex: "A^\\top A\\,\\Delta v = A^\\top(-I_t),\\quad \\lVert\\Delta v\\rVert < \\varepsilon",
    hints: ["看残差收敛曲线：每轮迭代的位移增量应逐步下降到 0。", "切换金字塔层数：层数越多，末端误差越小，越能捕获大位移。", "选中跟踪点后，可用「金字塔层 × 迭代」或「累计迭代」两条时间轴回放求解过程：同一时刻在两条轴上可互查，残差密度条显示每轮迭代的收敛快慢。", "输入来源选「摄像头」可对真实画面做光流：每 260 ms 取相邻两帧重新求解，画面静止时光流接近 0 属正确结果。"],
    pitfalls: ["单层 LK 只能跟踪小于半个窗口的位移，大运动会直接丢失。", "光照变化或无纹理区域会使 AᵀA 接近奇异，残差曲线不下降。"],
  },
  camera_calibration: {
    principle: "相机标定通过多姿态棋盘格角点的重投影误差，联合求解内参矩阵 K 与畸变系数 D；LM 优化迭代使 RMS 单调下降。",
    formula: "K, D = argmin Σ ‖π(Xᵢ; K, D) − pᵢ‖²",
    latex: "K,D = \\arg\\min \\sum_i \\lVert \\pi(X_i; K, D) - p_i \\rVert^2",
    hints: ["看重投影误差热力图：亮区是定位偏差较大的角点。", "看优化收敛曲线：RMS 随迭代次数下降，最终趋于检测噪声水平。", "对比注入的 k1 与估计的 k1，理解多姿态对视畸变求解的重要性。"],
    pitfalls: ["单一视角（尤其只有面内旋转）是退化的，无法稳定求解焦距与畸变。", "重投影误差小不代表参数绝对正确，只代表该组参数能很好拟合观测。"],
  },
  depth_sensor_lab: {
    principle:
      "结构光与双目光靠三角测量（视差→深度），ToF 靠调制光的相位差，激光雷达靠逐点扫描测距；三者精度随距离的衰减规律完全不同。",
    formula: "Z = f·B/d，Z = c·φ/(4π·f_m)，Δ = 2·Z·tan(θ/2)",
    latex: "Z=\\frac{fB}{d},\\quad Z=\\frac{c\\varphi}{4\\pi f_m},\\quad \\Delta=2Z\\tan\\frac{\\theta}{2}",
    hints: [
      "结构光下把视差量化误差 Δd 从 0.1 调到 0.5，观察远距离误差如何按 Z² 放大。",
      "ToF 下降低调制频率，无模糊距离变大但误差也变大；超过无模糊距离时相位会卷绕。",
      "激光雷达下提高角分辨率，观察点间距下降与「远处点云变稀」的现象。",
    ],
    pitfalls: [
      "三种方式的误差单位都是米，但精度口径不同：结构光与点间距是几何精度，ToF 是单点测距统计误差。",
      "ToF 读数在超过无模糊距离后会折叠到近距离，这是混叠而不是算法失败。",
    ],
  },
  vqa_pipeline: {
    principle: "视觉问答把图像内容编码为标签向量、问题编码为语义向量，用余弦相似度选择最匹配的答案。",
    formula: "sim(a, b) = (a·b) / (||a||·||b||)",
    latex: "\\text{sim}(a,b) = \\frac{a \\cdot b}{\\lVert a \\rVert\\,\\lVert b \\rVert}",
    hints: ["切换不同问题，观察各类别激活强度的变化。", "对比相似度最高的类别与预期答案是否一致。"],
    pitfalls: ["简化模型只考察语义相似度，不包含真实的空间关系推理。"],
  },
  clip_alignment: {
    principle: "CLIP 用图像塔与文本塔分别编码，把两类向量投影到同一语义空间；通过对称 InfoNCE 拉近匹配图文、推远负样本，零样本分类就是对候选文本的相似度排序。",
    formula: "sim(i,t) = (i·t) / (||i||·||t||),  p_k = softmax(sim(i,t_k)/T)",
    latex: "\\text{sim}(i,t)=\\frac{i\\cdot t}{\\lVert i\\rVert\\,\\lVert t\\rVert},\\quad p_k=\\mathrm{softmax}\\big(\\text{sim}(i,t_k)/T\\big)",
    hints: ["切换 prompt 模板，观察同一图像的文本向量变化如何影响相似度矩阵。", "把温度 T 从 0.5 降到 0.05，观察 Top-K 概率分布变尖锐。", "在自定义标签里输入新类别，验证零样本分类无需重新训练。"],
    pitfalls: ["相似度矩阵的对角线不保证一定最高：模板措辞与场景噪声都会影响结果。", "温度不改变相似度排序，只改变 softmax 概率的集中程度。"],
  },

  // 上机实验转化的案例
  "lab2-filter-compare": {
    principle: "椒盐噪声是极端的 0/255 值。线性滤波用邻域加权平均稀释噪声，中值滤波排序后取中间值，能把孤立极值直接排除。",
    formula: "PSNR = 10·log10(255² / MSE)",
    latex: "\\text{PSNR} = 10\\log_{10}\\frac{255^2}{\\text{MSE}}",
    hints: ["固定核大小 3×3，逐渐增大噪声比例，观察三种滤波 PSNR 的差距。", "把核增大到 7×7，比较 PSNR 与细节损失。"],
    pitfalls: ["PSNR 只看像素误差，过度平滑也能得到较高 PSNR，但细节已被抹掉。"],
  },
  "lab2-edge-operators": {
    principle: "四种算子分别用一阶或二阶差分响应灰度变化。Roberts 用 2×2 交叉差分，Prewitt/Sobel 用 3×3 平滑差分，Laplacian 是二阶导。",
    formula: "G = |Gx| + |Gy|",
    latex: "G = |G_x| + |G_y|",
    hints: ["把 sigma 从 0 调到 1.5，观察噪声敏感度下降与边缘变粗。", "提高二值阈值，看四算子的边缘占比如何变化。"],
    pitfalls: ["微分结果可能为负，必须用 CV_32F/CV_16S 保存后再取绝对值，否则会截断。"],
  },
  "lab3-bow-explorer": {
    principle: "BoVW 把局部描述子量化到视觉词典，统计直方图后用 SVM 分类。单特征强弱决定上限，联合特征只有互补时才有收益。",
    formula: "hist[k] = count(quantize(d) = k),  k = 1..K",
    hints: ["在柱状图里切换特征，对照 69.05% 与 42.86% 的差距。", "观察 k 从 25 增到 200 时 SIFT 的收益递减。"],
    pitfalls: ["联合弱特征不会提升准确率：SIFT+ORB 只有 60.48%，低于最佳单特征。"],
  },
  "lab3-lenet-draw": {
    principle: "LeNet-5 用两层卷积与平均池化逐层提取笔画特征，再由三层全连接输出 10 类概率；实验三教师模型在 MNIST 测试集上达到 98.12%。",
    formula: "p_k = e^(z_k) / Σ(j=1→10) e^(z_j)",
    latex: "p_k = \\frac{e^{z_k}}{\\sum_{j=1}^{10} e^{z_j}}",
    hints: [
      "先写一个居中的 0~9，保持笔画粗细与 MNIST 接近。",
      "同一个数字分别用「MNIST 原图」与「自动整理笔画」识别，对比概率差异。",
      "故意写偏或写出边界，观察高置信度误判。",
    ],
    pitfalls: [
      "高概率不等于正确：实验三中一张「9」以 99.87% 置信度被判为「4」。",
      "预处理与训练分布不一致时（例如笔画过细、白底黑字未反色），准确率会明显下降。",
    ],
  },
  "lab4-meanshift": {
    principle: "Mean Shift 把每个样本作为初始中心，反复移动到半径邻域内的均值，直到位移小于阈值；无需预设簇数。",
    formula: "c^(t+1) = mean{ x_j : ‖x_j − c^(t)‖ ≤ r }",
    latex: "c^{(t+1)} = \\frac{1}{|N(c^{(t)})|}\\sum_{x \\in N(c^{(t)})} x",
    hints: ["半径从 1 慢慢加到 8，记录中心数每次减少的位置。", "观察轨迹线：半径越大，轨迹越短、合并越早。"],
    pitfalls: ["半径过大时不同簇会被一次平均合并，中心数骤减；这不是算法失败，而是尺度不匹配。"],
  },
  "lab4-slic-player": {
    principle: "SLIC 在五维空间 (x, y, L, a, b) 做局部 K-Means，距离由颜色项与空间项加权组成。",
    formula: "D² = D_c²/M² + D_s²/S²",
    latex: "D^2 = \\frac{D_c^2}{M^2} + \\frac{D_s^2}{S^2}",
    hints: ["在同一次回放中盯住帽檐与头发，看边界如何逐轮贴合。", "切换 M=5，对比最终边界的规则程度。"],
    pitfalls: ["M 越小并不总是越好：边界贴合颜色但形状细长，圆形度只有 0.128。"],
  },
  "lab4-canny-steps": {
    principle: "Canny 依次做高斯平滑、梯度计算、非极大值抑制、双阈值与滞后连接，目标是单像素宽、位置准确的闭合边缘。",
    formula: "M = √(Gx² + Gy²)，θ = atan2(Gy, Gx)",
    latex: "M = \\sqrt{G_x^2 + G_y^2},\\quad \\theta = \\operatorname{atan2}(G_y, G_x)",
    hints: ["把 sigma 调到 0.3，观察噪声如何在 NMS 后大量残留。", "只改高阈值，观察强边缘数量的变化。"],
    pitfalls: ["NMS 必须沿梯度方向比较幅值；用角度值代替幅值是比较常见的实现错误。"],
  },
  "lab4-transpose-conv": {
    principle: "转置卷积把输入元素乘以卷积核后按 stride 摆放，重叠位置相加；输出尺寸由 H·s + max(k−s, 0) 决定。",
    formula: "H_out = H_in·s + max(k − s, 0)",
    latex: "H_{out} = H_{in}\\cdot s + \\max(k - s, 0)",
    hints: ["固定 s=2，把 k 从 1 加到 3，观察输出何时开始重叠。", "把输入 d 改为 0，看非零元素与元素和如何变化。"],
    pitfalls: ["转置卷积不是卷积的逆运算，它只保证形状关系，不恢复原始像素。"],
  },
  "lab5-yolo-decode": {
    principle: "YOLO v3 用 σ(t) 把中心偏移限制在负责网格内，用指数恢复相对于 Anchor 的宽高。",
    formula: "b_x = σ(t_x) + c_x，b_w = p_w·e^{t_w}",
    latex: "b_x = \\sigma(t_x) + c_x,\\quad b_w = p_w e^{t_w}",
    hints: ["把 tx 从 −2 拉到 2，观察中心在格子内移动但不会跨格。", "只改 tw，观察框宽按指数变化。"],
    pitfalls: ["把 tx/ty 当成绝对坐标会得到越界框；它们始终是相对网格的偏移。"],
  },
  "lab5-letterbox": {
    principle: "Letterbox 等比缩放并补边到正方形输入，框坐标必须用同一组 (s, pad) 变换，否则标签会错位。",
    formula: "x′ = s·x + p_x，s = min(W_t/W, H_t/H)",
    latex: "x' = s\\cdot x + p_x,\\quad s = \\min(W_t/W,\\, H_t/H)",
    hints: ["把目标尺寸改成 640，观察补边减少、框尺寸变大。", "对比两张图中的框：位置比例应保持一致。"],
    pitfalls: ["只缩放图像不改 bbox，会让目标落到错误网格，训练标签完全失效。"],
  },
  "lab5-nms-lab": {
    principle: "后处理先用置信度阈值筛掉低分框，再对同类框按分数排序做 NMS，抑制 IoU 超过阈值的重复框。",
    formula: "keep = {b_i : IoU(b_i, b_j) < τ, score_i ≤ score_j}",
    latex: "\\text{keep} = \\{b_i : \\operatorname{IoU}(b_i,b_j) < \\tau\\}",
    hints: ["固定 IoU=0.45，逐步提高置信度阈值，观察保留数与类别分布。", "把 IoU 降到 0.1，观察相邻目标是否被误删。"],
    pitfalls: ["置信度阈值与 NMS 阈值作用在不同维度，不能互相替代；报告中的 23 与 22 不能直接比较，因为阈值不同。"],
  },

  // 第 10 章
  pose_lab: {
    principle: "MoveNet 先在缩放后的图像上预测 17 个关键点的热图与偏移，再取峰值得到坐标，最后按人体拓扑连线并叠加置信度。",
    formula: "p̂_k = argmax H_k，score_k = max H_k",
    latex: "\\hat{p}_k = \\arg\\max H_k,\\quad s_k = \\max H_k",
    hints: [
      "先用预设图跑单人 Thunder，记录延迟；再切到多人 Lightning，对比人数与延迟。",
      "把置信度阈值从 0.2 提到 0.5，观察低分关键点与对应骨骼淡出。",
      "点击关键点表中的行，在画布上定位该点的位置与分数。",
    ],
    pitfalls: [
      "多人模型并不会无限扩展人数，MoveNet MultiPose 单次最多 6 人。",
      "相机或上传图片分辨率过低时，手腕、脚踝等小关节置信度会明显下降。",
      "动作概率条是教学级分类器输出，不等于论文级动作识别精度。",
    ],
  },

  // 第 11 章
  gan_lab: {
    principle: "生成器 G 把潜变量映射为图像，判别器 D 判断真假；二者交替优化，最终 G 学会逼近训练数据分布。",
    formula: "min_G max_D E_x[log D(x)] + E_z[log(1 − D(G(z)))]",
    latex: "\\min_G\\max_D\\; \\mathbb{E}_x[\\log D(x)] + \\mathbb{E}_z[\\log(1-D(G(z)))]",
    hints: [
      "拖动潜变量 x/y，观察 4×4 网格整体风格如何连续变化。",
      "用轮次滑块从第 1 轮回放到第 10 轮，注意轮廓从噪声逐渐变成类别形状。",
      "打开模式坍塌示意，对比正常网格与高度重复的网格差异。",
    ],
    pitfalls: [
      "loss_g 与 loss_d 此消彼长是正常博弈，不是训练失败；要看样本质量而非单一 loss。",
      "GAN 没有分类准确率，不能用 Top-1 评价生成器。",
      "短轮次 CPU 训练只能得到粗略轮廓，不能与论文级高分辨率结果比较。",
    ],
  },
  vae_latent_lab: {
    principle:
      "VAE 用编码器输出潜变量的均值与方差并在训练时加 KL 约束，使潜空间连续、可插值；AE 只压缩重建，没有先验约束，潜空间容易出现空洞，插值时图像会破碎。",
    formula: "L = E_q[log p(x|z)] − D_KL(q(z|x) || p(z))",
    latex: "\\mathcal{L}=\\mathbb{E}_q[\\log p(x\\mid z)]-D_{\\mathrm{KL}}\\big(q(z\\mid x)\\,\\Vert\\,p(z)\\big)",
    hints: [
      "在 VAE 模式下沿两个潜点连线拖动 t，观察图像平滑渐变。",
      "切到 AE 模式拖同一条线，注意中段出现断裂或趋灰的「非法」潜点。",
      "潜空间网格中相邻格子的差异越小，说明解码器越连续。",
    ],
    pitfalls: [
      "解码器是教学用示意映射，不是训练好的 VAE 权重，不能据此评价生成质量。",
      "KL 项过强会牺牲重建细节（模糊），过弱则退化成 AE 的离散潜空间。",
    ],
  },
  meanshift_lab: {
    principle:
      "生成式跟踪先建目标的外观模型，再在置信图上搜索最相似区域。MeanShift 在颜色相似度置信图上沿密度梯度迭代，窗口加权质心逐步收敛到目标位置。",
    formula: "m(x) = Σ_i w_i·g(‖x−x_i‖/h)·x_i / Σ_i w_i·g(‖x−x_i‖/h)",
    latex: "m(x)=\\frac{\\sum_i w_i\\,g\\!\\left(\\lVert x-x_i\\rVert/h\\right)x_i}{\\sum_i w_i\\,g\\!\\left(\\lVert x-x_i\\rVert/h\\right)}",
    hints: [
      "先把目标位移调到 0，观察窗口从起点几步收敛到目标中心。",
      "逐步增大目标位移，窗口可能落入背景的局部极大，收敛步数增加甚至定位错误。",
      "增大带宽让搜索更稳但精度下降；减小带宽容易卡在局部极值。",
    ],
    pitfalls: [
      "置信图由确定性合成颜色场生成，响应真实计算，但不是真实视频跟踪结果。",
      "MeanShift 只看颜色相似度，目标与背景颜色接近时必然失败，这也是后续判别式方法的动机。",
    ],
  },
  siam_kcf_lab: {
    principle:
      "KCF 用循环移位样本在傅里叶域训练岭回归相关滤波器，响应峰值即目标位置；SiamFC 用孪生网络对模板与搜索区域做互相关，在线零更新。前者靠逐帧更新适应外观，后者靠离线学习的通用相似度。",
    formula: "f(z) = F⁻¹( F(k^{xz}) ⊙ F(α) )",
    latex: "f(z)=\\mathcal{F}^{-1}\\big(\\mathcal{F}(k^{xz})\\odot\\mathcal{F}(\\alpha)\\big)",
    hints: [
      "对比两张响应热图：峰值都应落在目标斑块上，但旁瓣形状不同。",
      "增大遮挡比例：KCF 的模板被遮挡物污染，峰值偏移变大；SiamFC 模板不变但响应值下降。",
      "调高斯核 σ 观察响应图的平滑程度与旁瓣抑制。",
    ],
    pitfalls: [
      "这里的相关运算在 64×64 合成块上真实计算，但网络特征被替换为灰度模板，不能等同于论文精度。",
      "零更新不是万能的：外观剧变时 SiamFC 也会漂移，工程上常配合尺度搜索与置信度判据。",
    ],
  },
  mot_assoc_lab: {
    principle:
      "多目标跟踪的核心是数据关联：用 IoU 构造代价矩阵，再用匈牙利算法做一对一分配，把检测框接续到已有轨迹 ID 上。SORT 直接丢弃低分检测，ByteTrack 用低分框二次匹配救回被遮挡目标。",
    formula: "min Σ_i C[i, π(i)]，s.t. π 为一一映射",
    latex: "\\min_{\\pi}\\sum_i C[i,\\pi(i)],\\quad \\pi\\ \\text{为一一映射}",
    hints: [
      "切到 SORT 模式，把高分阈值提高到 0.6，观察低分框对应的轨迹如何丢失。",
      "切到 ByteTrack，同一阈值下低分框参与二次匹配，救回数上升且不新建 ID。",
      "调低 IoU 门限会让更多检测被判为不匹配，注意未匹配轨迹数的变化。",
    ],
    pitfalls: [
      "匈牙利只给当前帧的最优分配，错误匹配会沿轨迹传播，需要外观特征与缓存状态兜底。",
      "低分框二次匹配只用于救回已有轨迹，用它新建 ID 会显著增加误检与 ID 膨胀。",
    ],
  },
  traditional_detect_lab: {
    principle:
      "传统检测用滑动窗口枚举候选位置，用模板匹配（NCC）或分类器给每个窗口打分。Viola-Jones 靠 Haar 特征、积分图把矩形求和降到 O(1)，再用 AdaBoost 级联快速丢弃背景窗口；DPM 用根滤波与部件滤波建模形变。",
    formula: "NCC = Σ(I−Ī)(T−T̄) / √(Σ(I−Ī)²·Σ(T−T̄)²)",
    latex: "\\mathrm{NCC}=\\frac{\\sum (I-\\bar I)(T-\\bar T)}{\\sqrt{\\sum (I-\\bar I)^2\\sum (T-\\bar T)^2}}",
    hints: [
      "把步长从 2 调到 8，观察滑窗次数下降与峰值定位精度变差。",
      "增加尺度数：多尺度滑窗能框住缩放后的目标，但计算量按尺度数线性增加。",
      "提高 NCC 阈值会减少候选，过低则背景纹理大量入选。",
    ],
    pitfalls: [
      "模板匹配对旋转、尺度与形变都很敏感，DPM 的部件模型正是为缓解形变而设计。",
      "积分图只加速矩形特征求和，不减少需要评估的窗口数量，级联才是真正的加速手段。",
    ],
  },
  detr_match_lab: {
    principle:
      "锚框式检测器对同一目标产生多个高重叠候选，靠 NMS 事后去重；DETR 系用固定数量的查询与匈牙利一对一匹配做集合预测，直接从结构上消除重复，因此不需要 NMS。",
    formula: "L = Σ_i [ −log p̂_{σ(i)}(c_i) + 1(c_i≠∅)·L_box(b_i, b̂_{σ(i)}) ]",
    latex: "\\mathcal{L}=\\sum_i\\left[-\\log\\hat p_{\\sigma(i)}(c_i)+\\mathbb{1}_{c_i\\neq\\varnothing}\\,L_{\\text{box}}(b_i,\\hat b_{\\sigma(i)})\\right]",
    hints: [
      "先看锚框+NMS：把 IoU 阈值从 0.7 降到 0.3，保留框数明显减少，说明 NMS 阈值是敏感超参。",
      "切到集合预测：匈牙利分配让每个真值恰好对应一个查询，其余查询判为 no-object。",
      "对比两种模式的「重复框数」：集合预测应恒为 0。",
    ],
    pitfalls: [
      "一对一匹配消除了重复框，但带来收敛慢的问题，DETR 系后续工作主要围绕训练效率改进。",
      "no-object 查询不是错误，它承担「没有目标」的显式表达。",
    ],
  },
  anomaly_detect_lab: {
    principle:
      "工业异常检测通常只有正常样本。PatchCore 用预训练特征构建正常块记忆库，测试时逐块找最近邻距离，距离越大越异常；WinCLIP 则借 CLIP 的图文对齐做零样本缺陷判定。",
    formula: "s(x) = max_{p∈P(x)} min_{m∈M} ‖f(p) − m‖₂",
    latex: "s(x)=\\max_{p\\in P(x)}\\min_{m\\in M}\\lVert f(p)-m\\rVert_2",
    hints: [
      "先看正常样本：异常分数应低于判定阈值。",
      "切到缺陷样本，观察异常热图是否集中划痕/污点位置。",
      "降低记忆库采样比例会丢失正常模式，正常样本也可能被判为异常。",
    ],
    pitfalls: [
      "特征被简化为块内均值/方差/梯度能量三维，是 PatchCore 的教学化替代，不是预训练特征。",
      "阈值必须用正常验证集标定；用缺陷样本调阈值等于提前看答案。",
    ],
  },
  restoration_lab: {
    principle:
      "传统复原用固定算子（均值/高斯/中值）按先验平滑噪声，参数人工设定；学习型复原用数据训练网络在保细节的同时去噪，SwinIR 用窗口自注意力、HAT 用混合通道注意力与重叠交叉注意力、MambaIRv2 用状态空间方程做线性复杂度全局建模。",
    formula: "PSNR = 10·log₁₀(255² / MSE)，SSIM = (2μxμy+C₁)(2σxy+C₂) / ((μx²+μy²+C₁)(σx²+σy²+C₂))",
    latex: "\\mathrm{PSNR}=10\\log_{10}\\frac{255^2}{\\mathrm{MSE}},\\quad \\mathrm{SSIM}=\\frac{(2\\mu_x\\mu_y+C_1)(2\\sigma_{xy}+C_2)}{(\\mu_x^2+\\mu_y^2+C_1)(\\sigma_x^2+\\sigma_y^2+C_2)}",
    hints: [
      "固定方法为中值滤波，逐步增大噪声 σ，观察 PSNR 先升后降的拐点。",
      "开启模糊退化后对比三种方法的 SSIM：过度平滑会拉高 PSNR 但压低 SSIM。",
      "切换「学习型复原（演示算子）」看边缘保留差异，再读下方三张卡片理解真实网络的结构差异。",
    ],
    pitfalls: [
      "演示用的「学习型复原」是固定可分离算子的组合，不含任何训练权重，不能当作 SwinIR/HAT 的效果。",
      "PSNR 与 SSIM 都基于与真值比较，真实场景没有干净真值，只能用无参考指标或下游任务评估。",
    ],
  },
  pose_heatmap_lab: {
    principle:
      "姿态估计为每个关键点回归一张高斯热图，推理时取峰值得到整数坐标；在峰值邻域做加权质心或叠加偏移回归可得到亚像素坐标，减小量化误差。",
    formula: "H_k(x,y)=exp(−((x−x_k)²+(y−y_k)²)/2σ²)，p̂ = Σ w·p / Σ w",
    latex: "H_k(x,y)=e^{-\\frac{(x-x_k)^2+(y-y_k)^2}{2\\sigma^2}},\\quad \\hat p=\\frac{\\sum w\\,p}{\\sum w}",
    hints: [
      "把热图分辨率从 64 降到 16，观察 argmax 的量化误差如何放大。",
      "对比 argmax（红点）与质心解码（蓝点）：后者的平均误差应更小。",
      "把 σ 调得很小，热图退化成单点，质心解码失去优势；σ 过大则峰值被邻点干扰。",
    ],
    pitfalls: [
      "PCK@0.2 以图像短边的 20% 为阈值，尺度不同不能直接横向比较。",
      "热图分辨率越低，量化误差越大；这正是实际模型输出偏移量（offset）分支的原因。",
    ],
  },
};

export function getGuidance(caseId: string): CaseGuidance {
  return caseGuidance[caseId] ?? generic;
}
