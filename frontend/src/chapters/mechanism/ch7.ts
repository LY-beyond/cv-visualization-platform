import type { MechanismContent } from "./types";

/** 第 7 章 目标跟踪 */
export const ch7Mechanism: MechanismContent = [
  {
    id: "sot-vs-mot",
    title: "SOT 与 MOT：两条任务、两套指标",
    takeaway: "单目标跟踪是「首帧给框、逐帧定位」，多目标跟踪是「每帧检测、数据关联」——前者拼匹配，后者拼关联。",
    pipeline: ["首帧初始化 / 逐帧检测", "运动预测", "外观匹配", "状态更新", "轨迹管理（MOT）"],
    paragraphs: [
      "SOT（单目标跟踪）在首帧给定目标框，后续每帧在上一帧位置附近搜索同一目标，输出 1 条轨迹。它的核心挑战是目标外观随时间变化（旋转、形变、遮挡、光照）——跟踪器需要决定「模型要不要更新、更新多少」，这是一场与漂移（drift）的持久战。",
      "MOT（多目标跟踪）每帧检测所有目标，核心是数据关联：把当前帧的检测框分配给已有轨迹（延续）或新建轨迹，还要处理「轨迹丢了」与「误检框」两类垃圾。指标用 HOTA（兼顾检测与关联质量）与 IDF1（身份一致性），MOT17~MOT20（行人）、DanceTrack（外观相似 + 复杂运动）是标准基准。",
      "SOT 的标准基准 OTB50/OTB100 定义了两个指标：Success 曲线（IoU 超阈值 t 的帧占比随 t 从 0 扫到 1）与曲线下面积 AUC；Precision 是中心位置误差小于 20 像素的帧占比——注意它不是分类准确率，只是中心点距离的阈值化。序列的 15 个属性（光照、遮挡、尺度变化、低分辨率等）用于分析各算法的短板场景。",
    ],
    formulas: [
      {
        name: "Success 与 AUC",
        expression: "SR(t) = #{IoU ≥ t}/N，AUC = ∫₀¹ SR(t)dt",
        latex: "\\mathrm{SR}(t) = \\frac{\\{\\mathrm{IoU} \\ge t\\}}{N},\\quad \\mathrm{AUC} = \\int_0^1 \\mathrm{SR}(t)\\,dt",
        note: "SOT 最常用的综合指标；SR@0.5 为常用读数。",
      },
    ],
    sources: [
      { label: "Wu, Lim, Yang, Object Tracking Benchmark (OTB), IEEE TPAMI 2015", note: "OTB 基准与 Success/Precision 指标的出处" },
      { label: "TrackingNet 数据集", note: "首个大规模 SOT 数据集（3 万+ 视频）", link: "https://trackingnet.org/" },
      { label: "MOTChallenge", note: "MOT 标准基准与 HOTA 指标", link: "https://motchallenge.net/" },
    ],
  },
  {
    id: "generative-tracking",
    title: "生成式跟踪：表观模型的相似度搜索",
    takeaway: "生成式方法的哲学是「先建目标的样子，再找最像的地方」——MeanShift、光流、稀疏表示与粒子滤波都是这一思想的不同实现。",
    pipeline: ["首帧建表观模型", "候选区域搜索", "相似度/重构误差计算", "选最优位置", "模型更新"],
    paragraphs: [
      "MeanShift 在颜色直方图置信图上沿密度梯度迭代：目标模型是首帧目标的直方图，候选位置用 Bhattacharyya 系数衡量相似度，每步向相似度上升方向平移，收敛到目标位置。它无需搜索窗口、速度极快，但对快速运动与外观变化敏感。课程实验 meanshift_lab 把置信图、窗口迭代轨迹与收敛步数做成了可调视图；光流的约束方程与 L-K 迭代分别由 flow_constraint 与 optical_flow_lk 对应。",
      "光流跟踪基于三个假设——亮度恒定（同一物理点在相邻帧灰度不变）、小运动、空间平滑——导出约束方程 I_x·u + I_y·v + I_t = 0。单个像素 1 个方程 2 个未知数欠定，Lucas-Kanade 在角点邻域开窗口做最小二乘补全约束；跟踪时在目标框内的角点集合上估计位移，RANSAC 剔除离群位移后更新框。L-K 光流至今仍是视频稳定、手势跟踪的常青工具。",
      "稀疏表示（L1 Tracker，2009）把跟踪变成稀疏重构问题：目标候选区域 ≈ 目标模板字典 + 平凡模板（遮挡模板）字典的稀疏线性组合，重构误差最小的候选即目标位置。平凡模板只允许遮挡区域激活——这是第一个显式建模遮挡的跟踪器，鲁棒性思想影响深远，但 L1 优化每帧求解耗时，落地受限。",
      "粒子滤波用一组带权重的随机样本（粒子）近似目标状态的后验分布：每个粒子代表一个「位置 + 速度」假设，按观测相似度加权重采样后传播。它天然支持多峰分布（目标暂时丢失时粒子散开探索），是贝叶斯跟踪的代表实现。",
    ],
    formulas: [
      {
        name: "光流约束方程",
        expression: "Iₓu + I_yv + I_t = 0",
        latex: "I_x u + I_y v + I_t = 0",
        note: "亮度恒定 + 小运动假设的产物；角点处开窗口最小二乘求解。",
      },
    ],
    sources: [
      { label: "Comaniciu, Ramesh, Meer, Kernel-Based Object Tracking, IEEE TPAMI 2003", note: "MeanShift 跟踪的正式形式化" },
      { label: "Lucas, Kanade, An Iterative Image Registration Technique with an Application to Stereo Vision, IJCAI 1981", note: "L-K 光流的原始论文" },
      { label: "Mei, Ling, Robust Visual Tracking and Vehicle Classification via Sparse Representation (L1Tracker), ICCV 2009", note: "稀疏表示跟踪与遮挡模板" },
    ],
  },
  {
    id: "kcf",
    title: "KCF：循环矩阵让相关滤波快起来",
    takeaway: "KCF 用「循环移位样本 + 傅里叶域对角化」把相关滤波训练压到毫秒级，是判别式跟踪的经典之作。",
    pipeline: ["提取目标特征", "循环移位生成训练样本", "训练岭回归滤波器", "傅里叶域响应图", "峰值即新位置"],
    paragraphs: [
      "判别式跟踪与生成式的根本区别：它显式学习「目标 vs 背景」的分类器，负样本（背景）参与训练，因此更能利用环境信息。相关滤波（MOSSE，2010）是这一路线的起点——在目标周围密集采样正负样本，训练一个滤波器 h，使其与目标区域的相关响应在目标中心出现峰值。",
      "KCF（Kernelized Correlation Filters，2015）的数学核心是把「密集采样」变成代数问题：以目标区域为中心做循环移位，得到的全部样本构成循环矩阵，而循环矩阵可被离散傅里叶矩阵对角化——岭回归的求逆由此降到傅里叶域的逐元素运算，训练与检测都是 FFT 级别，速度可达数百 FPS。核技巧（线性核 → 高斯核）进一步提升了响应图的判别性。",
      "KCF 时代的工程变量包括特征（HOG/颜色）、尺度处理（独立尺度金字塔）、在线更新（外观模型逐帧插值）等。判别式滤波路线在 VOT 竞赛上统治多年，直到孪生网络以「离线训练的通用相似度函数」接过接力棒——但 KCF 的「循环矩阵 + FFT」仍是「用数学结构换计算量」的教科书案例。",
    ],
    sources: [
      {
        label: "Henriques et al., High-Speed Tracking with Kernelized Correlation Filters, IEEE TPAMI 2015",
        note: "KCF 期刊版：循环矩阵对角化与核技巧的完整推导",
      },
      { label: "Bolme et al., MOSSE: Visual Object Tracking using Adaptive Correlation Filters, CVPR 2010", note: "相关滤波跟踪的起点" },
    ],
  },
  {
    id: "kalman-filter",
    title: "卡尔曼滤波：预测与观测的最优融合",
    takeaway: "卡尔曼滤波是「预测 → 测量 → 校正」的循环，用协方差自动权衡「信预测」还是「信观测」——SORT 级别的多目标跟踪靠它维持轨迹。",
    pipeline: ["状态预测（运动模型）", "协方差传播", "观测修正", "增益计算", "状态更新"],
    paragraphs: [
      "跟踪中的目标状态通常包含位置与速度，用线性运动模型（匀速/匀加速）预测下一帧状态：预测方程把状态与协方差同时前推（加上过程噪声 Q）。当检测器给出观测（边界框中心）时，用观测修正预测——修正的权重就是卡尔曼增益 K。",
      "增益的直觉表达：K = P̂Hᵀ(H P̂ Hᵀ + R)⁻¹，其中 P̂ 是预测协方差（预测的不确定度）、R 是观测噪声。预测越不确定（P̂ 大）增益越大、越信观测；观测噪声越大（R 大）增益越小、越信预测。过程噪声 Q 调大 → 跟踪器更敏捷但抖动，调小 → 更平滑但跟不上急转——这是 SORT 系统调参的核心旋钮。",
      "在 SORT/DeepSORT/ByteTrack 中，每条轨迹维护一个卡尔曼滤波器：每帧先预测所有轨迹的框（无观测也能预测，用于「目标被短暂遮挡时继续推进」），再用匹配成功的检测框做更新。位置用边界框的中心与宽高（或简化为只有中心 + 尺度），速度是它们的一阶差分——8 维状态、线性动力学，每帧每轨迹的计算成本微乎其微。",
    ],
    formulas: [
      {
        name: "状态预测",
        expression: "x̂ₖ = F·xₖ₋₁，P̂ₖ = F·Pₖ₋₁·Fᵀ + Q",
        latex: "\\hat{x}_k = F x_{k-1},\\quad \\hat{P}_k = F P_{k-1} F^\\top + Q",
        note: "F 为状态转移矩阵，Q 为过程噪声。",
      },
      {
        name: "卡尔曼增益",
        expression: "K = P̂Hᵀ(H P̂ Hᵀ + R)⁻¹",
        latex: "K = \\hat{P}H^\\top(H\\hat{P}H^\\top + R)^{-1}",
        note: "增益越大越信任当前观测。",
      },
      {
        name: "状态更新",
        expression: "xₖ = x̂ₖ + K(zₖ − H x̂ₖ)",
        latex: "x_k = \\hat{x}_k + K(z_k - H\\hat{x}_k)",
        note: "z 为观测；括号内是观测与预测的残差。",
      },
    ],
    sources: [
      { label: "Kalman, A New Approach to Linear Filtering and Prediction Problems, ASME J. Basic Eng. 1960", note: "卡尔曼滤波原始论文" },
      { label: "Bewley et al., SORT: Simple Online and Realtime Tracking, ICIP 2016", note: "卡尔曼 + IoU 关联的最简 MOT", link: "https://arxiv.org/abs/1602.00763" },
    ],
  },
  {
    id: "deep-sot",
    title: "深度单目标跟踪：MDNet 与 SiamFC",
    takeaway: "深度 SOT 的两条路线：在线更新的逐帧分类器（MDNet）与离线训练的通用相似度函数（SiamFC），后者以速度胜出并开启孪生时代。",
    pipeline: ["模板 / 搜索区域", "共享 CNN 提特征", "相似度计算", "响应峰值定位", "（在线更新）"],
    paragraphs: [
      "MDNet（2016）把跟踪建模为逐帧二分类：共享卷积层提取通用特征，fc6 层每个视频独立（离线阶段多域训练学通用特征，在线阶段冻结卷积层、只训 fc6）。在线更新用难负样本挖掘——把分类器认为「像目标」的背景块加进训练，防止模型被相似物体骗走。精度高但速度约 1 FPS，且每个视频都要单独训练。",
      "SiamFC（2016）换了一种哲学：跟踪 = 学习一个通用的相似度函数。离线阶段用大量视频对训练孪生网络——首帧目标模板 z 与当前帧搜索区域 x 分别过同一个 CNN，全图做互相关 z ⋆ x 得到响应图，峰值即目标位置。在线阶段零更新、一次卷积扫完所有候选位置（约 86 FPS），以精度换速度。",
      "孪生路线的后续（SiamRPN 加入候选框回归、SiamRPN++ 加深骨干与多尺度、SiamFC++ 改进质量估计）持续逼近 VOT 榜首。课程实验 sot_metric_lab 可以动手计算 Success/Precision，siam_kcf_lab 把 KCF 相关滤波与 SiamFC 互相关的响应图并排显示，mot_assoc_lab 则把 SORT 与 ByteTrack 的数据关联差异做成可调阈值——理解「跟踪器好坏」在指标与关联决策上意味着什么。",
    ],
    sources: [
      {
        label: "Nam, Han, Learning Multi-Domain Convolutional Neural Networks for Visual Tracking (MDNet), CVPR 2016",
        note: "多域训练 + 在线难负挖掘",
        link: "https://arxiv.org/abs/1510.07945",
      },
      {
        label: "Bertinetto et al., Fully-Convolutional Siamese Networks for Object Tracking (SiamFC), ECCVW 2016",
        note: "孪生互相关跟踪的开山之作",
        link: "https://arxiv.org/abs/1606.09549",
      },
    ],
  },
  {
    id: "mot-paradigms",
    title: "多目标跟踪：从 IoU 关联到分桶匹配",
    takeaway: "MOT 的工程核心是「关联策略」——SORT/DeepSORT/ByteTrack 三代系统的演进，本质是越来越聪明地处理低置信度检测。",
    pipeline: ["逐帧检测", "轨迹状态预测", "关联匹配", "轨迹更新 / 新建 / 删除", "输出带 ID 轨迹"],
    paragraphs: [
      "SORT（2016）是极简基线：卡尔曼滤波预测每条轨迹的下一帧框，用 IoU 作为代价做匈牙利匹配——预测框与检测框 IoU 越大越可能属于同一目标。未匹配上的轨迹立即删除（无缓存）、未匹配的检测新建轨迹。速度极快（260 FPS），但遮挡导致 ID 频繁切换。",
      "DeepSORT（2017）补上外观：给每条轨迹维护一个 ReID 嵌入（CNN 提取的人体外观向量），关联分两级——级联匹配优先处理近期活跃轨迹（马氏距离过滤 + 余弦相似度匹配），剩余的再做 IoU 二次匹配。轨迹增加 lost 状态，缓存 max_age 帧后才删除，被遮挡目标重新出现时能找回原 ID。级联「优先近期」的设计抑制了长时间丢失轨迹的误关联。",
      "ByteTrack（2022）的关键观察：低置信度检测框（0.1~0.5）往往是被遮挡目标的残影，丢弃它们等于放弃救回遮挡目标。方案是置信度分桶：高分框先与全部轨迹匹配（卡尔曼预测框 + IoU），第二轮用低分框只去匹配「第一轮未匹配上的轨迹」——且低分框绝不新建轨迹（防止误检生根）。它不用 ReID 特征却在 MOT17 上超过所有 ReID 方法，证明了「检测质量 + 关联策略」的潜力。MOT 四大路线中，TBD（先检测后跟踪）是工程主力，JDE 把检测与 ReID 嵌入联合训练，端到端查询式用 Transformer 做全局关联。",
    ],
    sources: [
      { label: "Bewley et al., SORT, ICIP 2016", note: "卡尔曼 + IoU 关联", link: "https://arxiv.org/abs/1602.00763" },
      {
        label: "Wojke et al., Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT), ICIP 2017",
        note: "ReID 外观 + 级联匹配",
        link: "https://arxiv.org/abs/1703.07402",
      },
      {
        label: "Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022",
        note: "低分框分桶利用的开源标杆",
        link: "https://arxiv.org/abs/2110.06864",
      },
    ],
  },
];
