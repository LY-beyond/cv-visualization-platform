import type { MechanismContent } from "./types";

/** 第 10 章 人体姿态估计 */
export const ch10Mechanism: MechanismContent = [
  {
    id: "pose-paradigms",
    title: "自顶向下与自底向上：两种计算分工",
    takeaway: "先找人再找点，还是先找点再分组——速度与人数的依赖关系由这个选择决定。",
    pipeline: ["人体检测 / 关键点预测", "单人姿态 / 关键点分组", "骨架连线", "置信度过滤"],
    paragraphs: [
      "自顶向下（Top-down）先检测人体框，再对每个人体框独立估计关键点。优点是单人估计可以利用裁剪后的高分辨率输入、精度高；缺点是计算量与人数线性相关——画面里 10 个人就要跑 10 次单人姿态网络。代表：DeepPose、Hourglass、HRNet、AlphaPose。",
      "自底向上（Bottom-up）反过来：先对全图一次性预测所有人的所有关键点，再用分组算法把「属于同一个人」的点组装起来。OpenPose 用部位亲和场（PAF）编码肢体两端的连接方向，按方向一致性逐段组装骨架；MoveNet MultiPose 在单次前向中输出最多 6 人的关键点。速度与人数基本无关，适合多人实时场景。",
      "COCO 关键点标准定义 17 个点：鼻、双眼、双耳、双肩、双肘、双腕、双髋、双膝、双踝。评价用 OKS（Object Keypoint Similarity，关键点版 IoU，按骨骼长度归一化距离）与 AP@0.5~0.95。平台 pose_lab 实验基于 MoveNet 实时推理，可以直观对比两种范式。",
    ],
    sources: [
      {
        label: "Cao et al., OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields, IEEE TPAMI 2019",
        note: "自底向上的经典系统",
        link: "https://arxiv.org/abs/1611.08050",
      },
      { label: "Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014", note: "17 关键点标准与 OKS 评价" },
    ],
  },
  {
    id: "heatmap-regression",
    title: "热图回归：把定位变成逐像素分类",
    takeaway: "与其直接回归坐标，不如为每个关键点预测一张高斯热图——表示更适合卷积网络，精度也更高。",
    pipeline: ["图像缩放到固定尺寸", "骨干提特征", "每关键点一张热图", "取峰值", "映射回原图"],
    paragraphs: [
      "热图回归为每个关键点 k 生成一张与输入同比例的概率图 H_k，真值是在关键点位置放置的高斯核（方差 σ 控制容忍度）。网络用逐像素 MSE 或交叉熵回归热图，推理时取峰值位置得到坐标。「分类式」表示的优势：热图保留了位置分布的软信息（峰值尖锐程度 = 置信度），且与卷积的空间结构天然匹配，比直接回归坐标收敛更容易。",
      "架构演进围绕「保持高分辨率」：Hourglass（2016）用对称的下采样-上采样 + 跳跃连接反复精化热图；Simple Baselines（2018）证明「ResNet 骨干 + 三个转置卷积」就足够强，热图分辨率 4×；HRNet（2020）贯穿全程维持高分辨率表示，并行多尺度分支反复交换信息，关键点定位精度最高，成为姿态估计的骨干标配。",
      "自底向上系统的热图处理不同：所有人的同类关键点画在同一张热图上（多峰），峰值分组交给 PAF 或嵌入向量聚类。两种范式在热图表示上汇合——差异只在「分组发生在前还是后」。",
    ],
    formulas: [
      {
        name: "热图目标",
        expression: "H_k(x, y) = exp(−((x−x_k)² + (y−y_k)²) / (2σ²))",
        latex: "H_k(x,y) = \\exp\\!\\left(-\\frac{(x-x_k)^2+(y-y_k)^2}{2\\sigma^2}\\right)",
        note: "以真值关键点为中心的高斯核；σ 决定定位容忍度。",
      },
      {
        name: "关键点解码",
        expression: "(x̂_k, ŷ_k) = argmax_{x,y} H_k(x, y)",
        latex: "(\\hat{x}_k,\\hat{y}_k) = \\arg\\max_{x,y} H_k(x,y)",
        note: "取热图峰值，再按缩放比例映射回原图。",
      },
    ],
    sources: [
      {
        label: "Newell et al., Stacked Hourglass Networks for Human Pose Estimation, ECCV 2016",
        note: "对称编解码热图架构",
        link: "https://arxiv.org/abs/1603.06937",
      },
      {
        label: "Xiao et al., Simple Baselines for Human Pose Estimation and Tracking, ECCV 2018",
        note: "骨干 + 转置卷积的极简强基线",
        link: "https://arxiv.org/abs/1804.06208",
      },
      {
        label: "Sun et al., Deep High-Resolution Representation Learning (HRNet), IEEE TPAMI 2020",
        note: "全程高分辨率表示",
        link: "https://arxiv.org/abs/1908.10379",
      },
    ],
  },
  {
    id: "pose-decode-metrics",
    title: "解码精度与评价：亚像素修正与 PCK",
    takeaway: "热图分辨率是坐标精度的上限——亚像素解码与偏移回归在峰值之外再挖一层精度。",
    pipeline: ["热图峰值", "偏移 / 角分布修正", "亚像素坐标", "缩放回原图", "OKS / PCK 评价"],
    paragraphs: [
      "峰值解码的量化误差可达热图步长的一半（stride=4 时误差上限 2 像素）。DARK（Distribution-Aware coordinate Representation of KeYpoint，CVPR 2020）用峰值周围的分布信息解码：对热图峰值的 log 分布拟合二维高斯，用高斯中心作为亚像素坐标；简单版本是在峰值邻域做加权质心。这些技巧不需要改网络、零推理开销，平均提升 1~2 个 AP。",
      "评价方面，PCK（Percentage of Correct Keypoints）定义「预测点与真值距离 ≤ α·图像尺寸」的比例，α=0.2 即 PCK@0.2，阈值宽松、适合教学与移动端演示；学术基准用 OKS——按每条骨骼的面积与长度归一化距离，得到关键点版 IoU，再按 COCO 规则算 AP。",
      "课程实验把评价做成实时可视化：pose_lab 在摄像头画面上叠加骨架与关键点置信度，pose_heatmap_lab 则由真值关键点生成高斯热图，对比 argmax 与邻域质心解码的误差并统计 PCK@0.2；动作识别链路（实验七）则进一步把姿态序列转成特征向量。理解「热图 → 峰值 → 坐标 → 指标」这条链，就能看懂任何姿态论文的实验表。",
    ],
    formulas: [
      {
        name: "PCK@0.2",
        expression: "PCK = (1/K) Σ_k 1[ ||p̂_k − p_k|| ≤ 0.2·s ]",
        latex: "\\text{PCK} = \\frac{1}{K}\\sum_k \\mathbf{1}\\left[\\lVert \\hat{p}_k-p_k\\rVert \\le 0.2\\,s\\right]",
        note: "s 为图像短边；α 比例可按任务调整。",
      },
    ],
    sources: [
      {
        label: "Zhang et al., Distribution-Aware Coordinate Representation for Human Pose Estimation (DARK), CVPR 2020",
        note: "亚像素解码技巧",
        link: "https://arxiv.org/abs/1910.06278",
      },
      { label: "Andriluka et al., 2D Human Pose Estimation: New Benchmark and Pose Track Challenge, IEEE TPAMI 2014", note: "PCK 指标的系统化定义" },
    ],
  },
  {
    id: "pose-realtime",
    title: "轻量实时姿态：MoveNet 的工程取舍",
    takeaway: "浏览器级实时姿态的关键是「精度换速度」——轻量主干、低分辨率热图、一次前向多人。",
    pipeline: ["输入 192×192 / 256×256", "轻量主干（MobileNet 系）", "17 张低分辨率热图", "亚像素解码", "浏览器实时渲染"],
    paragraphs: [
      "MoveNet（TensorFlow.js，2021）为浏览器实时姿态设计：Lightning 用 MobileNetV3 小骨干在 192×192 输入上运行，多数消费级设备可达 50+ FPS；Thunder 用更大输入（256×256）与更深主干换取精度。输出 17 个 COCO 关键点的坐标与置信度，配套的亚像素解码让低分辨率热图也能输出精细坐标。",
      "MultiPose 模型把范式切换到自底向上：一次前向同时输出最多 6 人的 17 关键点，适合课堂演示与小团队场景。与服务器端方案（HRNet 系）相比，MoveNet 在复杂遮挡与密集人群上的精度明显更弱——它的设计目标是「任何笔记本摄像头都能实时跑」，精度预算向速度倾斜。",
      "工程实践的三条经验：其一，输入尺寸对速度影响最大，先用低分辨率验证需求再考虑升级；其二，置信度阈值（典型 0.3）过滤遮挡点，比强行连线更稳；其三，骨架时序平滑（指数滑动平均）能显著消除抖动，代价是动作延迟。平台 pose_lab 的实时演示正是这些取舍的活教材。",
    ],
    sources: [
      {
        label: "TensorFlow Blog, Pose Estimation and Action Recognition with MoveNet",
        note: "MoveNet 模型设计与使用指南",
        link: "https://blog.tensorflow.org/2021/08/pose-estimation-and-action-recognition-with-movenet.html",
      },
      { label: "Google MediaPipe Pose", note: "33 关键点实时姿态的浏览器与移动端方案", link: "https://developers.google.com/mediapipe" },
    ],
  },
];
