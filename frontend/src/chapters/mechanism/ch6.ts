import type { MechanismContent } from "./types";

/** 第 6 章 识别：生物特征与深度人脸识别 */
export const ch6Mechanism: MechanismContent = [
  {
    id: "recognition-basics",
    title: "识别问题的三要素与工作模式",
    takeaway: "识别 = 把样本映射到语义空间 + 按某种规则比对，1:1 与 1:N 两种模式的指标体系完全不同。",
    pipeline: ["特征提取", "空间映射", "模板注册", "比对决策", "阈值校准"],
    paragraphs: [
      "课件把识别问题拆成三要素：视觉单元（用什么表征样本——指纹细节点、虹膜编码、人脸嵌入向量）、语义空间（表征所在的空间与度量——欧氏距离、余弦相似度或海明距离）、决策方式（比对规则与阈值）。任何识别系统都可以用这三要素描述清楚，不同算法的差异就是在三要素上做不同选择。",
      "工作模式区分验证与辨识：验证（1:1）判断「当前样本是否为宣称的那个人」，输出相似度分数与阈值判定，指标用 FAR（错误接受率）与 FRR（错误拒绝率）的 ROC 曲线、等错误率 EER；辨识（1:N）回答「当前样本是谁」，在一库模板中检索，指标用 Rank-1 识别率与 CMC 曲线。1:N 的难度远高于 1:1——库越大，相似 impostor 出现的概率越高，这就是「大库识别」对嵌入空间判别性要求苛刻的原因。",
      "生物特征的选择标准是可采集性、唯一性、稳定性与防伪性的折中：指纹最成熟但怕磨损；虹膜最稳定但采集要求高；人脸非接触、体验最好但受光照姿态影响、且防伪（活体检测）是刚需。课程后续按指纹 → 虹膜 → 人脸三条线展开。",
    ],
    sources: [
      { label: "Jain, Ross, Prabhakar, An Introduction to Biometric Recognition, IEEE Trans. CSVT 2004", note: "生物特征识别的总览综述" },
      { label: "ISO/IEC 19795-1:2021, Biometric performance testing and reporting", note: "FAR/FRR/EER 等指标的国际标准定义" },
    ],
  },
  {
    id: "fingerprint",
    title: "指纹识别：从图像到细节点匹配",
    takeaway: "指纹算法链的本质是把图像级证据压缩成百量级的结构化特征点，再用点集匹配做判定。",
    pipeline: ["传感采集", "图像增强", "二值化细化", "细节点提取", "点集匹配决策"],
    paragraphs: [
      "采集阶段三种传感器各有取舍：光学传感器成像面积大、成本低但怕湿手指；电容传感器测量指纹脊谷的电容差，体积小适合手机；超声波传感器穿透皮肤表层，对脏污手指更鲁棒。原始指纹图像常伴随噪声、断裂的脊线与疤痕，因此增强（方向场估计 + Gabor 滤波）是精度的第一道关口——方向场描述脊线的局部走向，Gabor 滤波沿方向增强脊谷对比。",
      "特征提取的三级层次：一级特征是全局模式（弓形、箕形、斗形）；二级特征是细节点（minutiae）——脊线末梢与分叉，一张指纹约 30~60 个，是匹配的主要依据；三级特征是孔、点、脊线形状等微观信息，只有高分辨率采集才可用。提取流程为二值化（脊线黑白化）→ 细化（脊线缩成单像素骨架）→ 在骨架上检测端点与分叉点，并记录其位置、方向与类型。",
      "匹配阶段比较两枚指纹的细节点集合：经典算法用「点对配准验证」——随机选一对细节点估计平移旋转变换，把两套点集对齐后统计重合率，与 RANSAC 的假设-验证思想完全同源；或用结构化方法记录细节点间的相对关系做图匹配。模板的存储量只有几百字节，这是指纹系统可以大规模部署的关键。活体检测（假指纹攻击）是部署层的必备环节。",
    ],
    figures: [
      {
        src: "/assets/course/ch6/ch6-fingerprint.jpg",
        caption: "指纹细节点提取与匹配流程",
        explanation:
          "课件图完整展示了算法链：左上原始指纹图像 → 方向场与增强后的脊线图 → 二值化细化后的骨架 → 标出的细节点（端点与分叉）→ 两枚指纹的细节点对齐匹配。注意最终的匹配只依赖几十个几何点，而非整幅图像。",
      },
    ],
    sources: [
      { label: "Maltoni, Maio, Jain, Prabhakar, Handbook of Fingerprint Recognition, 3rd ed., Springer 2022", note: "指纹识别的权威专著，算法链各环节的出处" },
      { label: "Mehtre, Murthy, Role of directional filters in fingerprint feature extraction, Pattern Recognition Letters 1995", note: "方向场 + Gabor 增强的经典做法" },
    ],
  },
  {
    id: "iris",
    title: "虹膜识别：Gabor 编码与海明距离",
    takeaway: "虹膜算法把「环形纹理」展开成极坐标矩形、用 2D Gabor 滤波编码相位、用海明距离判定——全套流程只有 64 字节模板。",
    pipeline: ["虹膜定位（内外圆）", "极坐标归一化", "2D Gabor 滤波", "相位二值编码", "海明距离比对"],
    paragraphs: [
      "虹膜是瞳孔与巩膜之间的环形纹理，其细节（沟壑、斑点、放射纹）在发育期定型、终身基本不变。算法的第一步是定位：在内圈找瞳孔圆（灰度极小 + 圆检测），外圈用圆 Hough 变换找虹膜边界，眼睑与睫毛通过掩膜剔除。定位精度直接决定后续一切——偏移 1 个像素都会让纹理错位。",
      "归一化把环形虹膜展开成固定尺寸的极坐标矩形（Daugman 称之为 rubber sheet model）：角度方向 0~2π、半径方向内圈到外圈，展开为 512×64 矩形，抵消瞳孔缩放与视角偏移。编码用 2D Gabor 滤波器组——它同时具有频率选择与方向选择特性，能捕捉虹膜纹理在不同频率与方向的「相位」；对每个滤波位置取输出的实虚部符号得到二位编码，整幅虹膜约 2048 位（256 字节）。",
      "比对用加权的海明距离：逐位异或统计差异比例，被眼睑/睫毛/反光遮挡的位置不计入。阈值可自由调节以在 FAR 与 FRR 间权衡——虹膜系统可以做到 FAR 百万分之一以下而 FRR 仍在百分之几，是唯一能在「极低错误接受」档位工作的大规模生物特征。Daugman 的原始论文至今仍是这个领域的教科书。",
    ],
    formulas: [
      {
        name: "海明距离",
        expression: "HD = (1/N) · Σ(i=1→N) A_i ⊕ B_i",
        latex: "\\text{HD} = \\frac{1}{N}\\sum_{i=1}^{N} A_i \\oplus B_i",
        note: "逐位异或后取均值；遮挡位不计入 N，即加权海明距离。",
      },
    ],
    sources: [
      {
        label: "Daugman, High confidence visual recognition of persons by a test of statistical independence, IEEE TPAMI 1993",
        note: "虹膜识别的奠基论文：rubber sheet、Gabor 编码与海明距离",
      },
      {
        label: "Daugman, How Iris Recognition Works, IEEE Trans. CSVT 2004",
        note: "完整流程的科普级阐述",
        link: "https://www.cl.cam.ac.uk/~jgd1000/",
      },
    ],
  },
  {
    id: "face-deep",
    title: "深度人脸识别三部曲：DeepFace、FaceNet 与 ArcFace",
    takeaway: "深度人脸识别的三次跃迁分别解决了「对齐」「度量学习」「类别间隔」三个问题，最终把人脸变成 512 维超球面上的点。",
    pipeline: ["人脸检测对齐", "骨干网络提特征", "L2 归一化嵌入", "余弦相似度比对", "阈值判定"],
    paragraphs: [
      "DeepFace（CVPR 2014）确立了「对齐 + 深度特征」的框架：先用 3D 模型把人脸重对齐到正面（ frontalization），再用局部连接层 + 权值共享混合的网络提特征，在 LFW 上首次接近人类水平（97.35%）。它的关键贡献是证明「对齐质量」与「特征学习」同等重要——此后所有系统都把五点对齐（双眼、鼻、嘴角）作为标准前处理。",
      "FaceNet（CVPR 2015）改了训练目标：不再训练分类器，而是直接用 Triplet Loss 学嵌入——对每张人脸取一个同人的 anchor、一个同人正样本、一个异人负样本，让 anchor 到正样本的距离小于到负样本的距离加 margin。优化直接发生在「距离」这个最终使用指标上，学到 128 维嵌入可直接用欧氏距离比对。Triplet 采样策略（hard negative mining）是其成败关键。",
      "ArcFace（CVPR 2019）把 margin 从「距离空间」搬到「角度空间」：在 softmax 的分类权重与特征之间引入角度间隔 m，要求正确类别的角度 θ_y 满足 cos(θ_y + m) 的判别条件。由于特征先做 L2 归一化，分类过程等价于在超球面上按角度分类，ArcFace 等于给每个类别的「扇区」之间强制留出间隔——类内更紧、类间更开，且角度间隔天然对应人脸比对的余弦度量。它至今仍是开源人脸识别（InsightFace）的主力损失。",
    ],
    figures: [
      {
        src: "/assets/course/ch6/ch6-arcface.jpg",
        caption: "ArcFace 角度间隔与超球面嵌入",
        explanation:
          "课件图左侧示意在超球面上，ArcFace 为正确类别增加角度间隔 m 后的决策边界（相比 softmax 的边界更宽）；右侧展示训练后同类人脸聚成紧致簇、不同类之间角度拉开。理解这张图的关键：L2 归一化后特征只保留方向信息，分类与比对都发生在角度空间。",
      },
    ],
    formulas: [
      {
        name: "Triplet Loss",
        expression: "L = max(0, ||f(a) − f(p)||² − ||f(a) − f(n)||² + margin)",
        latex: "L = \\max(0, \\lVert f(a)-f(p)\\rVert^2 - \\lVert f(a)-f(n)\\rVert^2 + m)",
        note: "FaceNet 用其学习 128 维嵌入，margin 典型值 0.2。",
      },
      {
        name: "ArcFace 角度间隔",
        expression: "L = −log( e^(s·cos(θ_y + m)) / (e^(s·cos(θ_y + m)) + Σ(j≠y) e^(s·cos θ_j)) )",
        latex: "L = -\\log\\frac{e^{s\\cos(\\theta_y + m)}}{e^{s\\cos(\\theta_y + m)} + \\sum_{j \\ne y} e^{s\\cos\\theta_j}}",
        note: "在角度空间为正确类别加间隔 m，s 为缩放因子。",
      },
    ],
    sources: [
      {
        label: "Taigman et al., DeepFace: Closing the Gap to Human-Level Performance in Face Verification, CVPR 2014",
        note: "3D 对齐 + 深度特征的第一份完整方案",
      },
      {
        label: "Schroff, Kalenichenko, Philbin, FaceNet: A Unified Embedding for Face Recognition and Clustering, CVPR 2015",
        note: "Triplet Loss 嵌入学习",
        link: "https://arxiv.org/abs/1503.03832",
      },
      {
        label: "Deng, Guo, Xue, Zafeiriou, ArcFace: Additive Angular Margin Loss for Deep Face Recognition, CVPR 2019",
        note: "角度间隔损失，开源人脸识别主力",
        link: "https://arxiv.org/abs/1801.07698",
      },
    ],
  },
  {
    id: "retinaface",
    title: "RetinaFace：多任务人脸检测与关键点对齐",
    takeaway: "把人脸框、五关键点与 3D 稠密对齐统一进单阶段检测器，让「检测」直接输出「对齐」所需的全部信息。",
    pipeline: ["特征金字塔骨干", "多任务检测头", "框 + 五点回归", "NMS", "按关键点对齐"],
    paragraphs: [
      "RetinaFace 基于 RetinaNet 式的单阶段检测器（FPN 特征金字塔 + 每级锚框），但把检测头扩展为多任务：除了框分类与回归，每个锚框同时回归五个关键点（双眼中心、鼻尖、两侧嘴角）。关键点监督信号反过来增强特征——迫使网络理解「脸的内部结构」而不只是「这里有个框」，在难样本（大姿态、遮挡、模糊）上的定位精度显著提升。",
      "论文的另一半贡献是 3D 稠密对齐监督：在标注了 3D 人脸模型的子集上，额外预测稠密的人脸对齐场，进一步改善大姿态下的鲁棒性。在 WIDER FACE 硬集上，RetinaFace 长期是开源最强的人脸检测器之一，被几乎所有后续人脸识别流水线（InsightFace 等）用作默认前端。",
      "对齐环节把检测输出转换为识别输入：按五关键点做相似变换（或 3D 变换）把人脸归一化到标准 112×112 姿态，识别骨干（ArcFace 等）只对齐后的人脸建模。检测 → 关键点 → 对齐 → 嵌入 → 比对，就是一张人脸从图像走进模板库的完整旅程。",
    ],
    figures: [
      {
        src: "/assets/course/ch6/ch6-retinaface.jpg",
        caption: "RetinaFace 多任务人脸检测",
        explanation:
          "课件图展示 RetinaFace 的输出：每个人脸除边界框外还有五个关键点（绿色）与稠密对齐点（如有标注）。金字塔式的多尺度骨干让小人脸在大特征图上被检出——这正是它在 WIDER FACE 硬集上表现出色的原因。",
      },
    ],
    sources: [
      {
        label: "Deng et al., RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild, CVPR 2020",
        note: "多任务单阶段人脸检测",
        link: "https://arxiv.org/abs/1905.00641",
      },
      { label: "WIDER FACE 数据集", note: "人脸检测标准基准", link: "http://shuoyang1213.me/WIDERFACE/" },
    ],
  },
];
