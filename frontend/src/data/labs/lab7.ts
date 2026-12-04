import { labAsset, type LabMeta } from "./types";
import { motionFrames } from "./lab7Motion";

/**
 * 实验七 · 人体姿态识别、行为识别与时序跟踪。
 * 数值一律取自《计算机视觉实验七_完整实验报告》（报告日期 2026 年 12 月 3 日）与
 * exp7_results 下各 summary.json / predictions.json / motion.csv 原始数据，并标注来源。
 */
export const lab7: LabMeta = {
  id: "lab7",
  title: "上机实验七 · 人体姿态识别、行为识别与时序跟踪",
  date: "2026-12",
  cover: labAsset("lab7/images/alphapose_img.png"),
  tags: ["AlphaPose", "OpenPose", "I3D", "Farneback 光流", "卡尔曼滤波", "关节点滤波", "Deep SORT", "多目标跟踪"],
  summary:
    "七个练习串起「姿态 → 行为 → 时序」完整链路：AlphaPose 与 OpenPose 两种姿态估计范式对比、I3D 动作分类、Farneback 稠密光流、卡尔曼滤波系列 Notebook、人体关节点卡尔曼平滑，以及 YOLOv5 + Deep SORT 多目标跟踪；全部为预训练推理 + 传统算法，不涉及训练。",
  goals: [
    "理解「先检测后估计」的姿态估计链路，区分检测漏检与热图弱两类失败。",
    "对比 COCO-17 与 BODY_25 关键点体系，理解点数多不等于精度高。",
    "掌握视频动作分类的采样方式与 softmax 分数解读（分数 ≠ 数据集准确率）。",
    "用光流与卡尔曼滤波理解时序估计、平滑与滞后的折中。",
    "掌握多目标跟踪的 ID 机制，区分漏检与 ID 切换。",
  ],
  sections: [
    {
      id: "overview",
      title: "实验概览与环境",
      paragraphs: [
        "七个实验 = 4 个预训练推理（AlphaPose / OpenPose / I3D / YOLOv5+Deep SORT）+ 3 个传统算法（Farneback 光流、卡尔曼滤波系列、关节点滤波）。环境为阿里云 PAI-DSW（A10 GPU，Ubuntu 22.04，PyTorch 2.8.0+cu128）；除 OpenPose 需现场编译 CPU 原生程序外，其余六个实验均一次运行成功（报告·环境说明 表 0-1）。",
        "所有关键数字均与 exp7_results 下的 summary.json / predictions.json / keypoints.json / CSV 原始数据交叉验证一致；唯一出入是光流 max_magnitude 全局峰值——报告正文写 17.6（仅为帧 300 采样点的值），CSV 实际全局峰值为 44.96，本页曲线以 CSV 原始数据为准。",
      ],
    },
    {
      id: "alphapose",
      title: "练习一 · AlphaPose 姿态识别",
      caseIds: ["pose_lab"],
      bullets: [
        "链路：YOLOv5s 检测（213 层 / 7,225,885 参数）→ FastPose ResNet50 输出 COCO-17 关键点（裁剪仿射到 192×256 + 热图解码）（报告·练习一）。",
        "单图 person-1.jpg（640×480，cuda:0）耗时 5.731s、检测 4 人；视频 pose.mp4（205 帧）12.887s ≈ 15.9 FPS，共 1,025 人次检测 ≈ 5 人/帧（报告 表 1-1）。",
        "关键点置信度（第一人）：鼻 (327.5, 216.5) 0.910、左肩 (350.7, 214.2) 0.868、左腕 (367.0, 258.3) 0.879，与 keypoints.json 原始值逐位核对一致（报告 表 1-2）。",
        "失败分析：遮挡漏检来自姿态阶段热图弱；整人无骨架来自检测框阶段——检测漏检无法在姿态阶段恢复（报告·练习一·四）。",
      ],
    },
    {
      id: "openpose",
      title: "练习二 · OpenPose 姿态识别",
      bullets: [
        "自底向上范式：先做部位检测再把部位关联成骨架；BODY_25 权重 25 点（含脚趾/脚跟等脚部点），--net_resolution -1x160 --number_people_max 5（报告·练习二）。",
        "单图 person-2.jpg（480×640，3 人）1.305s；视频前 30 帧 42.062s ≈ 1.4s/帧（0.71 FPS），133 人次检测（报告 表 2-1）。",
        "对比发现：GPU 加速的 AlphaPose（15.9 FPS）比 CPU 原生 OpenPose（0.71 FPS）快约 20 倍以上，但 17 点与 25 点是不同标注体系，点数多 ≠ 精度高；低分辨率下远端小人脚部点位首先丢失（报告·练习二·四）。",
      ],
    },
    {
      id: "i3d",
      title: "练习三 · I3D 人体行为识别",
      caseIds: ["conv3d_receptive"],
      bullets: [
        "Inception-I3D RGB + Kinetics-400：前 10 秒取 3 个 64 帧窗口推理取平均，短片段重复末帧补足（报告·练习三）。",
        "archery.mp4（300 帧，cuda:0）2.446s ≈ 124 FPS：top1 archery 概率 1.000，第二名 throwing axe 仅 1.64e-9，前两名相差约 9 个数量级（报告 表 3-1 + predictions.json）。",
        "basketball.mp4（141 帧）2.010s ≈ 70 FPS：top1 shooting basketball 0.691、第二名 dodgeball 0.143，差距 0.548（报告 表 3-1）。",
        "关键提醒：softmax 分数是单次输入的判断，不能当数据集准确率；400 类之外的动作会被强行归类（报告·练习三·四）。",
      ],
    },
    {
      id: "flow",
      title: "练习四 · Farneback 稠密光流",
      caseIds: ["optical_flow_lk"],
      bullets: [
        "参数：cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)——金字塔 3 层、窗口 15（报告·练习四）。",
        "vtest.mp4（CPU）90.305s：输入 795 帧 → 输出 794 帧（光流定义在相邻帧对上，N 帧输入产生 N−1 帧输出）≈ 8.8 FPS（报告 表 4-1）。",
        "motion.csv 实测（794 行）：mean_magnitude 0.047~1.730、均值 0.301；max_magnitude 2.06~44.96、均值 14.62（CSV 原始数据，报告正文「峰值 17.6」为帧 300 采样点）。",
        "winsize 15→21 对比：光流场更平滑、噪点减少，但小目标与边缘细节变弱（报告·练习四·四）。",
      ],
    },
    {
      id: "kalman",
      title: "练习五 · 卡尔曼滤波系列",
      caseIds: ["tracking_kalman"],
      bullets: [
        "执行 balzer82/Kalman 原作者 10 本 Notebook（CV / CA / EKF-CTRV / EKF-CTRA / EKF-CHCV / 自适应等），共 54.427s、导出 83 幅图（报告 表 5-1）。",
        "默认 CV 模型 1.906s（7 幅图）；卡尔曼增益位置分量约 25 步后收敛稳定（报告 表 5-1 + 练习五·四）。",
        "R×4 观察：估计更信模型、轨迹更平滑但滞后略增；Q 增大则响应更快但可能抖动；固定随机种子 42 保证可比（报告·练习五·四）。",
        "模型差异：CV 状态 [x, y, ẋ, ẏ] 适合匀速；CA 状态 6 维含加速度，适合机动目标（Notebook 知识点）。",
      ],
    },
    {
      id: "jointkalman",
      title: "练习六 · 人体关节点卡尔曼跟踪",
      caseIds: ["pose_lab", "tracking_kalman"],
      bullets: [
        "每关节独立 KF2d 滤波（状态 [x, vx, y, vy]，dt=1 帧），BODY_25 测量映射到 COCO-17，置信度>0.15 为有效测量（报告·练习六）。",
        "pose.mp4 + 预置 OpenPose 测量：CPU 滤波 6.511s ≈ 31.5 FPS，205 帧 × 17 关节；joint_trajectories.csv 共 3,485 行（报告 表 6-1）。",
        "抖动定量（帧间位移均值）：左腕 5.39→2.76（平滑比 0.51，抖动降低约 49%）、鼻 4.08→2.70（0.66）、左踝 4.72→2.72（0.57）（报告 表 6-2）。",
        "结论：平滑必然引入滞后，快速运动的末端关节（腕/踝）偏差更明显——CV 模型对大加速度关节假设偏差大；目标切换时平滑无法恢复正确骨架（报告·练习六·四）。",
      ],
    },
    {
      id: "deepsort",
      title: "练习七 · YOLOv5 + Deep SORT 多目标跟踪",
      caseIds: ["sot_metric_lab", "tracking_kalman"],
      bullets: [
        "链路：YOLOv5s 检测 → Deep SORT（MobileNetV2 ReID，max_age=30、n_init=3）→ 带 ID 轨迹（报告·练习七）。",
        "vtest.mp4（cuda:0）125.509s（795 帧 ≈ 6.3 FPS），unique_track_ids=31；tracks.csv 共 4,597 行（报告 表 7-1）。",
        "存活最久轨迹：ID 4 帧 11~375（361 帧）、ID 9（347 帧）、ID 17（344 帧）、ID 5（342 帧）、ID 31（317 帧）（报告 表 7-2）。",
        "分析：超过 max_age=30 的长时间遮挡/离场重入会触发 ID 切换；漏检（无框）与 ID 切换（框在但编号变）需要区分；unique_track_ids 偏大于真实人数（报告·练习七·四）。",
      ],
    },
    {
      id: "summary",
      title: "实验总结",
      bullets: [
        "先检测后估计：检测漏检无法在下游恢复，整人无骨架与有框无点对应不同阶段。",
        "点数多 ≠ 精度高：COCO-17 与 BODY_25 是不同标注体系。",
        "softmax 分数 ≠ 数据集准确率：单次输入判断无统计意义。",
        "光流幅度 ≠ 物理速度：mean_magnitude 只反映帧间运动趋势。",
        "平滑与滞后是一对折中：R/Q 权衡决定滤波行为。",
        "unique_track_ids ≠ 真实人数：ID 切换会让计数偏大。",
      ],
    },
  ],
  charts: [
    {
      sectionId: "summary",
      title: "七个子实验处理速度（FPS）",
      source: "实验七报告 表 1-1 ~ 表 7-1（CUDA / CPU 设备来源已分开）",
      kind: "bar",
      data: {
        categories: ["AlphaPose", "OpenPose", "I3D·射箭", "I3D·投篮", "光流", "关节滤波", "Deep SORT"],
        series: [
          { name: "cuda:0（A10 GPU）", values: [15.9, 0, 124, 70, 0, 0, 6.3] },
          { name: "CPU", values: [0, 0.71, 0, 0, 8.8, 31.5, 0] },
        ],
        unit: "FPS",
      },
    },
    {
      sectionId: "i3d",
      title: "I3D 两组视频 Top-5 预测",
      source: "exp7_results 03_i3d predictions.json + 报告 表 3-1",
      kind: "table",
      data: {
        columns: ["排名", "射箭视频类别", "概率", "投篮视频类别", "概率"],
        rows: [
          [1, "archery", "1.000", "shooting basketball", "0.691"],
          [2, "throwing axe", "1.64e-9", "dodgeball", "0.143"],
          [3, "kicking field goal", "2.47e-15", "passing American football (not in game)", "0.054"],
          [4, "yawning", "1.13e-16", "dribbling basketball", "0.044"],
          [5, "disc golfing", "9.22e-17", "catching or throwing softball", "0.042"],
        ],
      },
    },
    {
      sectionId: "flow",
      title: "光流运动强度逐帧曲线（真实数据）",
      source: "exp7_results 04_optical_flow motion.csv（794 行，数值未修改；报告正文峰值 17.6 为帧 300 采样点，全局峰值 44.96 以 CSV 为准）",
      kind: "line",
      data: {
        x: motionFrames.map((item) => String(item.frame)),
        series: [
          { name: "mean_magnitude（平均幅度）", values: motionFrames.map((item) => item.meanMagnitude) },
          { name: "max_magnitude（最大幅度）", values: motionFrames.map((item) => item.maxMagnitude) },
        ],
        unit: "像素/帧",
      },
    },
    {
      sectionId: "jointkalman",
      title: "关节点滤波前后抖动对比",
      source: "实验七报告 表 6-2（帧间位移均值，像素）",
      kind: "bar",
      data: {
        categories: ["鼻 (0)", "左腕 (9)", "左踝 (15)"],
        series: [
          { name: "滤波前", values: [4.08, 5.39, 4.72] },
          { name: "滤波后", values: [2.7, 2.76, 2.72] },
        ],
        unit: "px",
      },
    },
    {
      sectionId: "deepsort",
      title: "Deep SORT 最长存活轨迹 Top-5",
      source: "实验七报告 表 7-2 + tracks.csv",
      kind: "table",
      data: {
        columns: ["轨迹 ID", "起止帧", "存活帧数"],
        rows: [
          [4, "11 ~ 375", 361],
          [9, "41 ~ 394", 347],
          [17, "148 ~ 523", 344],
          [5, "—", 342],
          [31, "—", 317],
        ],
      },
    },
  ],
  gallery: [
    { sectionId: "alphapose", src: labAsset("lab7/images/alphapose_img.png"), caption: "AlphaPose 单图结果：4 人 COCO-17 骨架（person-1.jpg，cuda:0，5.731s）" },
    { sectionId: "alphapose", src: labAsset("lab7/images/alphapose_frame_0000.jpg"), caption: "AlphaPose 视频结果关键帧（帧 0，共 205 帧 1,025 人次检测）" },
    { sectionId: "alphapose", src: labAsset("lab7/images/alphapose_frame_0100.jpg"), caption: "AlphaPose 视频结果关键帧（帧 100）" },
    { sectionId: "openpose", src: labAsset("lab7/images/openpose_input.jpg"), caption: "OpenPose 输入 person-2.jpg（480×640，3 人）" },
    { sectionId: "openpose", src: labAsset("lab7/images/openpose_rendered.png"), caption: "OpenPose BODY_25 渲染结果（25 点骨架，CPU 原生程序 1.305s）" },
    { sectionId: "i3d", src: labAsset("lab7/images/i3d_archery.jpg"), caption: "I3D 射箭分类结果卡：archery 概率 1.000，与第二名相差约 9 个数量级" },
    { sectionId: "i3d", src: labAsset("lab7/images/i3d_basketball.jpg"), caption: "I3D 投篮分类结果卡：shooting basketball 0.691 / dodgeball 0.143" },
    { sectionId: "flow", src: labAsset("lab7/images/flow_0000.jpg"), caption: "Farneback 光流可视化（帧 0；色相=方向、亮度=归一化幅度）" },
    { sectionId: "flow", src: labAsset("lab7/images/flow_0500.jpg"), caption: "Farneback 光流可视化（帧 500，768×576）" },
    { sectionId: "kalman", src: labAsset("lab7/images/kalman_cv_1.png"), caption: "卡尔曼 CV 模型 Notebook 输出 1（balzer82/Kalman，R×4 对比用）" },
    { sectionId: "kalman", src: labAsset("lab7/images/kalman_cv_2.png"), caption: "卡尔曼 CV 模型 Notebook 输出 2（增益约 25 步收敛）" },
    { sectionId: "jointkalman", src: labAsset("lab7/images/joint_kalman_0200.jpg"), caption: "关节点卡尔曼对比（帧 200）：原始红 / 滤波绿，左腕抖动降低约 49%" },
    { sectionId: "deepsort", src: labAsset("lab7/images/deepsort_frame_0000.jpg"), caption: "Deep SORT 帧 0：前几帧轨迹未确认（n_init=3），尚无 ID 标注" },
    { sectionId: "deepsort", src: labAsset("lab7/images/deepsort_frame_0200.jpg"), caption: "Deep SORT 帧 200：检测框 + ID 标注（unique_track_ids=31）" },
    { sectionId: "deepsort", src: labAsset("lab7/images/deepsort_frame_0500.jpg"), caption: "Deep SORT 帧 500：最长轨迹 ID 4 已存活 300+ 帧" },
  ],
  thoughtQuestions: [
    { q: "姿态估计「先检测后估计」中，漏检来自哪个阶段？", a: "有框无点说明姿态阶段热图弱；整人无骨架说明检测框缺失——检测漏检无法在姿态阶段恢复（报告·练习一·四）。" },
    { q: "为什么关键点从 17 个增到 25 个不等于精度更高？", a: "BODY_25 增加的是脚趾/脚跟等脚部点，与 COCO-17 是不同标注体系，指标不可直接比较；且低分辨率下远端脚部点首先丢失（报告·练习二·四）。" },
    { q: "为什么 I3D 的 softmax 分数不能当作数据集准确率？", a: "它是对单次输入的判断，没有对标签的统计意义；Kinetics-400 之外的动作也会被强行归类到 400 类之一（报告·练习三·四）。" },
    { q: "N 帧视频为什么产生 N−1 帧光流？相机移动会怎样？", a: "光流定义在相邻帧对之间，795 帧输入只产生 794 帧输出；相机会产生整体表观运动，与目标真实运动混叠（报告·练习四）。" },
    { q: "R×4 后滤波行为如何变化？增大 Q 呢？", a: "R 增大→更信模型、更平滑但滞后增加；Q 增大→响应更快但可能抖动。实验固定随机种子 42 保证可比（报告·练习五·四）。" },
    { q: "平滑比 0.51 意味着什么？为什么快速运动末端关节偏差更明显？", a: "左腕帧间位移均值从 5.39 降到 2.76，抖动降低约 49%；CV 匀速模型对大加速度关节（腕/踝）假设偏差大，平滑滞后在快速运动末端更明显（报告·练习六·四）。" },
    { q: "unique_track_ids=31 等于画面里的人数吗？", a: "不等于。超过 max_age=30 的遮挡/离场重入会换新 ID，计数偏大；漏检（无框）与 ID 切换（框在但编号变）要分开统计（报告·练习七·四）。" },
  ],
};
