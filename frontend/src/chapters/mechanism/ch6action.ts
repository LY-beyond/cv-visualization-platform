import type { MechanismContent } from "./types";

/** 第 6 章+ 人体动作识别 */
export const ch6ActionMechanism: MechanismContent = [
  {
    id: "action-tasks-data",
    title: "任务定义与四大基准数据集",
    takeaway: "动作识别回答「视频里发生了什么」，动作定位进一步回答「什么时候发生」——两者共用数据集但评价指标不同。",
    pipeline: ["视频切分", "特征提取", "时序建模", "动作分类", "（定位）时间区间回归"],
    paragraphs: [
      "动作识别给整段视频分配一个动作标签（分类问题），动作定位输出动作发生的起止时间（时序检测问题）。数据模态有四类：视觉视频（最主流）、可穿戴设备传感器、惯性传感器 IMU（轻量且隐私友好，但对佩戴位置敏感）与动作捕捉系统（精度高但环境受限）。课程实验七的人体动作识别即基于视觉模态。",
      "四个基准各有分工。UCF101：13,320 段视频、101 类，从 YouTube 收集，动作较简单、背景较静态，是新方法做基础验证的首选；HMDB51：约 7000 段、51 类，取自电影与网络，含大量细微复杂动作（如「抽烟」「跳墙」），鲁棒性要求更高；Kinetics-400：约 30 万片段、400 类，规模高两个数量级，核心用途是大规模预训练——几乎所有视频模型都先在 Kinetics 上预训练再迁移；NTU RGB+D 60/120：56880/114480 个样本，同步采集 RGB、深度、3D 骨骼（每帧 25 关节点）与红外，是骨骼序列与 RGB-D 研究的首选基准。",
      "评价指标上，分类用 Top-1 准确率，时序定位用 mAP@tIoU（时间区间版的 IoU 匹配）。选择数据集时要考虑目标场景：真实监控 footage 与 UCF101 的分布差异很大，Kinetics 预训练的模型迁移到监控场景往往还需要领域微调。",
    ],
    sources: [
      { label: "UCF101 数据集", note: "动作识别基础验证基准", link: "https://www.crcv.ucf.edu/data/UCF101.php" },
      { label: "HMDB51 数据集", note: "细微复杂动作基准", link: "https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/" },
      { label: "Kay et al., The Kinetics Human Action Video Dataset, arXiv 2017", note: "大规模视频预训练基准", link: "https://arxiv.org/abs/1705.06950" },
      { label: "NTU RGB+D 60/120 数据集", note: "骨骼与 RGB-D 多模态基准", link: "https://rose1.ntu.edu.sg/datasets/actionrecognition/" },
    ],
  },
  {
    id: "stip-bow",
    title: "传统流水线：时空兴趣点与视频词袋",
    takeaway: "传统方法把「动作」离散成时空中的局部事件，再用词袋统计事件的频率分布。",
    pipeline: ["时空兴趣点检测", "HOG/HOF 局部描述", "K-Means 构建时空词典", "词频直方图", "SVM 分类"],
    paragraphs: [
      "STIP（Space-Time Interest Points）把空间域的 Harris 角点推广到时间轴：在「空间上梯度变化、时间上也变化」的位置采样——挥手的末端、起跳的瞬间正是这类时空突变点。每个兴趣点邻域用 HOG（空间外观梯度）与 HOF（时间光流方向）联合描述，捕捉「长什么样」与「怎么动」。",
      "后续与图像词袋完全同构：所有视频的兴趣点描述子聚成时空词典，每段视频统计「用了哪些词、各用了多少次」得到直方图，最后 SVM 分类。Schüldt 等用这条流水线在 UCF sports 上验证了「局部时空事件 + 全局频率统计」的有效性。",
      "词袋的固有局限在视频中更突出：直方图完全丢失时序结构，「先蹲后跳」与「先跳后蹲」得到相同表示；兴趣点也偏向突变剧烈的动作，缓慢平稳的动作（如走路后期阶段）缺乏事件。这些局限正是 3D 卷积路线的出发点——让网络自己学习时序与空间联合的特征。",
    ],
    sources: [
      { label: "Laptev, On Space-Time Interest Points, ICCV 2005", note: "时空兴趣点检测的奠基工作" },
      { label: "Schüldt, Laptev, Caputo, Recognizing Human Actions: A Local SVM Approach, ICPR 2004", note: "词袋 + HOG/HOF 的动作分类" },
    ],
  },
  {
    id: "c3d",
    title: "C3D：3D 卷积的时空特征学习",
    takeaway: "3×3×3 的均匀卷积核同时扫过空间与时间，让网络自己学到「什么事件发生在什么位置、什么顺序」。",
    pipeline: ["16 帧片段输入", "3D 卷积逐层下采样", "时空特征图", "全连接聚合", "动作分类"],
    paragraphs: [
      "2D 卷积对视频会丢失帧间运动信息——把每帧独立卷积再聚合，等效于「看图识动作」。C3D 用 3×3×3 的三维卷积核：核在空间两维与时间一维上同时滑动，时间维上相邻帧的运动线索（位移、形变）直接参与卷积运算。输入为 16 帧 × 112×112 × 3 的片段张量，经若干层 3D 卷积 + 池化后输出时空特征。",
      "C3D 的优点是端到端学时空特征，免去双流法计算光流的开销；实验还表明其中层特征（conv4/conv5）通用性强，可作为视频任务的特征提取器。缺点同样明显：仅 11 层网络参数量达 321MB（超过 ResNet-152 的 235MB），收敛慢、不适合移动端——参数大的根源在于 3D 核本身参数是 2D 核的 3 倍，且时间维没有预训练红利。",
      "I3D（2017）给出折中方案：把在 ImageNet 上预训练好的 2D 网络（Inception）膨胀成 3D——2D 核复制 N 份后除以 N，等效「在时间维上平均」，再用 Kinetics 微调。这样既继承了 2D 预训练的表示能力，又获得了时间建模能力，参数量约为 C3D 的一半。2D 预训练 + 3D 微调由此成为视频模型的默认起点。",
    ],
    formulas: [
      {
        name: "C3D 输入张量",
        expression: "16 × 112 × 112 × 3",
        latex: "16 \\times 112 \\times 112 \\times 3",
        note: "帧数 × 帧高 × 帧宽 × 通道数；3D 卷积核 3×3×3 同时覆盖时间。",
      },
    ],
    sources: [
      {
        label: "Tran et al., Learning Spatiotemporal Features with 3D Convolutional Networks (C3D), ICCV 2015",
        note: "3D 卷积视频特征的代表作",
        link: "https://arxiv.org/abs/1412.0767",
      },
      {
        label: "Carreira, Zisserman, Quo Vadis, Action Recognition? (I3D), CVPR 2017",
        note: "2D 网络膨胀 + Kinetics 预训练",
        link: "https://arxiv.org/abs/1705.07750",
      },
    ],
  },
  {
    id: "two-stream",
    title: "双流网络：空间外观 + 时间光流的分工",
    takeaway: "双流架构用「一支看帧、一支看光流」显式分离外观与运动，是 3D 卷积之外最经典的时间建模方案。",
    pipeline: ["空间流：单帧 RGB", "时间流：连续帧光流", "各自 CNN 提特征", "融合（平均 / LSTM）", "动作分类"],
    paragraphs: [
      "Simonyan & Zisserman 的双流网络（Two-Stream，2014）基于一个先验分解：识别动作需要「场景里有什么」（空间流，单帧 RGB 分类）与「物体在怎么动」（时间流，多帧预计算的光流场作为输入）。两支网络分别训练，最后在 softmax 层做平均或训练一个融合层。光流提供了显式的运动编码，让时间流在数据不多时也能学到强判别特征。",
      "双流法的代价是光流计算：TV-L1 等经典光流算法每秒只能处理几帧，且光流文件占大量存储。TSN（Temporal Segment Networks，2016）进一步把长视频均匀分成 K 段、每段随机抽帧，双流网络处理采样帧后共识融合——解决「动作发生在整段视频，单片段信息不足」的问题。",
      "双流与 3D 卷积的对比是课程的知识点：双流先验强、样本效率高，但依赖光流计算；3D 端到端、无光流开销，但参数大、需要大规模预训练。I3D 证明两者可以合流——「2D 预训练膨胀成 3D」继承了双流的预训练优势与 3D 的端到端优势。",
    ],
    sources: [
      {
        label: "Simonyan, Zisserman, Two-Stream Convolutional Networks for Action Recognition in Videos, NeurIPS 2014",
        note: "双流网络原始论文",
        link: "https://arxiv.org/abs/1406.2199",
      },
      {
        label: "Wang et al., Temporal Segment Networks (TSN), ECCV 2016",
        note: "分段共识融合长视频",
        link: "https://arxiv.org/abs/1608.00859",
      },
    ],
  },
  {
    id: "action-localization",
    title: "时序动作定位：从滑窗到自底向上提议",
    takeaway: "时序定位是目标检测在时间轴上的投影：生成候选区间 → 分类 → 边界回归，三种范式对应三种提议策略。",
    pipeline: ["候选区间生成", "区间特征提取", "动作分类", "边界修正", "NMS 去重"],
    paragraphs: [
      "时间滑动窗口是最直接的方案：用多种时长（如 16/32/64 帧）的窗口沿时间轴滑过视频，每窗做动作分类，重叠窗口做 NMS。优点是实现简单，缺点是计算量大且边界精度受窗口步长限制。",
      "候选时序区间两阶段法模仿目标检测的 RPN：先由提议网络生成可能含动作的时间区间（起止点 + 置信度），再对每个区间提特征分类并修正边界。类比关系明确——「区间提议」对应「区域提议」，「tIoU」对应「IoU」。",
      "BSN（Boundary Sensitive Network，2018）把范式翻转为自底向上：先对每帧独立预测「动作开始的概率」与「动作结束的概率」，再把高概率的开始/结束点两两组合成候选区间，最后对候选分类打分。它不预设窗口时长，对动作速度变化更鲁棒，是时序提议的经典代表作。课程实验七的时序动作定位沙盘演示了三种范式的差异。",
    ],
    sources: [
      {
        label: "Lin et al., BSN: Boundary Sensitive Network for Temporal Action Proposal, ECCV 2018",
        note: "自底向上时序提议",
        link: "https://arxiv.org/abs/1808.06517",
      },
      { label: "Shou et al., Action Localization by Proposal Counting (SCNN), IEEE TPAMI 2017", note: "滑动窗口到候选区间的过渡工作" },
    ],
  },
  {
    id: "pose-driven",
    title: "姿态驱动的动作理解：骨架序列的第三条路",
    takeaway: "把人变成 K 个关节点的骨架序列，外观变化（衣服、光照、背景）被彻底剥离，模型专注「关节怎么动」。",
    pipeline: ["人体检测", "关键点提取（姿态估计）", "跨帧跟踪关联", "骨架序列归一化", "时序分类"],
    paragraphs: [
      "骨架路线的第一步是姿态估计：DeepPose（2014）用 CNN 直接回归 K 个关节点坐标，级联阶段逐级修正位移——第一级从整图粗估，第二级以第一级预测为中心裁剪放大再精修。AlphaPose（RMPE，2017）形成完整的「检测 → 姿态估计 → 跟踪」系统：单人姿态网络（STN 矫正 + Hourglass）在 COCO 上达到 72.3 mAP（首个 70+），参数化姿态空间预测（PSPM）缓解定位不准。",
      "P-CNN（2016）把骨架与外观结合：按身体部位（四肢、躯干）提取外观与光流特征，聚合到关键点位置拼接成部位级描述子。实验显示在真实含噪姿态下 P-CNN 的鲁棒性显著强于直接使用关键点坐标的 HLPF——骨架坐标对姿态估计误差敏感，部位级统计提供了缓冲。",
      "骨架序列的最终分类可以交给 3D CNN、图卷积（ST-GCN，把骨架建成时空图卷积）或简单的全连接时序网络。课程实验七的方案是：MediaPipe 提取 33 关键点 → 归一化成 14 维特征（关节角度、四肢相对躯干的运动幅度等）→ 滑动窗口统计 → 轻量分类器输出动作概率。骨架路线的独特优势是隐私友好（不传输原始画面）与跨场景稳定（不受背景干扰）。",
    ],
    sources: [
      {
        label: "Toshev, Szegedy, DeepPose: Human Pose Estimation via Deep Neural Networks, CVPR 2014",
        note: "CNN 直接回归关键点的开创工作",
        link: "https://arxiv.org/abs/1312.4659",
      },
      {
        label: "Fang et al., RMPE: Regional Multi-person Pose Estimation (AlphaPose), ICCV 2017",
        note: "检测 + 姿态 + 跟踪三阶段系统",
        link: "https://arxiv.org/abs/1612.00137",
      },
      {
        label: "Chao et al., A Simple Rep-Renewable representation for Action Recognition (P-CNN), CVPR 2016",
        note: "部位级外观 + 光流特征",
      },
      {
        label: "Yan, Xiong, Lin, Spatial Temporal Graph Convolutional Networks (ST-GCN), AAAI 2018",
        note: "骨架时空图卷积的代表",
        link: "https://arxiv.org/abs/1801.07455",
      },
    ],
  },
];
