/**
 * 学习路径：四大学习世界 → 关卡 → 前置关系 → 关联案例。
 * 关卡引用的案例 id 需与后端案例注册表一致，页面会过滤未知 id 并告警。
 */

export interface LearningCaseRef {
  chapterId: string;
  caseId: string;
  label?: string;
}

export interface LearningLevel {
  id: string;
  title: string;
  summary: string;
  task: string;
  input: string;
  output: string;
  core: string[];
  concepts: string[];
  metrics: string[];
  prerequisites: string[];
  cases: LearningCaseRef[];
}

export interface LearningWorld {
  id: string;
  title: string;
  description: string;
  levels: LearningLevel[];
}

export const learningWorlds: LearningWorld[] = [
  {
    id: "foundations",
    title: "基础视觉",
    description: "从图像表示、传统特征到几何配准，建立不依赖深度学习的视觉处理基础。",
    levels: [
      {
        id: "base-1",
        title: "认识视觉任务",
        summary: "先回答“计算机视觉在做什么”，再区分分类、分割、检测与识别四类任务。",
        task: "浏览发展时间线、方法对比与应用画廊，能说清传统方法与深度方法的差异。",
        input: "课程课件中的时间线与方法对比",
        output: "对视觉任务版图与两类方法取舍的完整认知",
        core: ["梳理发展四阶段", "对比特征来源与数据需求", "按行业归类典型应用"],
        concepts: ["视觉任务分类", "传统方法", "深度学习方法", "里程碑事件"],
        metrics: ["阶段数量", "对比维度"],
        prerequisites: [],
        cases: [
          { chapterId: "ch1", caseId: "timeline" },
          { chapterId: "ch1", caseId: "method_compare" },
          { chapterId: "ch1", caseId: "application_gallery" },
        ],
      },
      {
        id: "base-2",
        title: "图像表示与卷积",
        summary: "理解通道、灰度、HSV 与卷积、池化，掌握特征图尺寸的变化规律。",
        task: "切换图像通道，观察不同卷积核的输出，并推算输出特征图尺寸。",
        input: "示例图像与卷积核参数",
        output: "通道视图、卷积结果与输出尺寸公式",
        core: ["灰度加权", "卷积滑窗加权求和", "池化下采样", "输出尺寸计算"],
        concepts: ["RGB/HSV", "卷积核", "步长与填充", "最大/平均池化"],
        metrics: ["输出尺寸", "步长", "池化窗口"],
        prerequisites: ["base-1"],
        cases: [
          { chapterId: "ch2", caseId: "channel_viewer" },
          { chapterId: "ch2", caseId: "conv_slide" },
          { chapterId: "ch2", caseId: "pooling_demo" },
          { chapterId: "ch2", caseId: "lab2-filter-compare" },
          { chapterId: "ch2", caseId: "restoration_lab" },
        ],
      },
      {
        id: "base-3",
        title: "传统特征提取",
        summary: "LBP、SIFT、HOG 分别从纹理、尺度不变与梯度方向三个角度描述图像。",
        task: "比较三种特征的编码方式，判断它们各自适合什么任务。",
        input: "示例图像",
        output: "LBP 编码图、SIFT 关键点与 HOG 方向直方图",
        core: ["邻域明暗编码", "尺度空间极值检测", "梯度方向直方图统计"],
        concepts: ["光照鲁棒性", "尺度不变性", "旋转不变性", "特征维度"],
        metrics: ["关键点数量", "Cell 尺寸", "方向分箱数"],
        prerequisites: ["base-2"],
        cases: [
          { chapterId: "ch2", caseId: "lbp_demo" },
          { chapterId: "ch2", caseId: "sift_demo" },
          { chapterId: "ch2", caseId: "hog_demo" },
          { chapterId: "ch2", caseId: "harris_corners" },
          { chapterId: "ch2", caseId: "fast_corners" },
          { chapterId: "ch2", caseId: "lab2-edge-operators" },
        ],
      },
      {
        id: "base-4",
        title: "匹配与图像拼接",
        summary: "用特征点建立图像间对应关系，通过 RANSAC 剔除误匹配并完成全景融合。",
        task: "观察匹配连线，调整误差阈值筛选内点，解释拼接结果的接缝来源。",
        input: "两幅有重叠区域的图像",
        output: "匹配连线、内点标记、单应矩阵与全景图",
        core: ["特征描述符匹配", "最小点集估计变换", "内点统计", "重叠区域融合"],
        concepts: ["仿射变换", "单应矩阵", "RANSAC", "加权融合"],
        metrics: ["匹配数量", "内点比例", "误差阈值"],
        prerequisites: ["base-3"],
        cases: [
          { chapterId: "ch2-stitch", caseId: "feature_matching" },
          { chapterId: "ch2-stitch", caseId: "ransac_filter" },
          { chapterId: "ch2-stitch", caseId: "transform_demo" },
          { chapterId: "ch2-stitch", caseId: "stitch_preview" },
        ],
      },
      {
        id: "base-5",
        title: "频域分析",
        summary: "用 DFT、DCT 与 Haar 小波观察图像在不同频率上的组成，理解谱图、压缩与子带分解。",
        task: "切换三种变换，比较幅度谱、低频重建与四个小波子带，说明对数显示与原始功率统计的区别。",
        input: "合成图或上传图像",
        output: "幅度谱、低通重建、DCT 压缩重建与 LL/LH/HL/HH 子带",
        core: ["FFT 幅度谱", "log(1+|F|) 显示", "DCT 低频压缩", "Haar 子带分解"],
        concepts: ["频率", "功率谱", "DCT", "小波子带"],
        metrics: ["低/中/高频能量占比", "保留系数比例", "重建误差"],
        prerequisites: ["base-2"],
        cases: [{ chapterId: "ch2", caseId: "frequency_lab" }, { chapterId: "ch2", caseId: "perceptual_hash" }],
      },
    ],
  },
  {
    id: "deep-vision",
    title: "深度视觉",
    description: "从 BoW 传统分类过渡到 CNN，理解训练、评估与特征表示三个分析视角。",
    levels: [
      {
        id: "deep-1",
        title: "BoW 分类流程",
        summary: "用视觉词典把局部特征变成直方图，再交给分类器，是深度学习之前的主流分类范式。",
        task: "分步播放 BoW 流程，说明词典规模对表达力的影响。",
        input: "图像局部特征",
        output: "视觉词典、直方图表示与分类结果",
        core: ["特征提取", "K-Means 构造词典", "直方图量化", "SVM 分类"],
        concepts: ["视觉词典", "量化", "空间信息丢失"],
        metrics: ["词典规模", "当前步骤"],
        prerequisites: ["base-2"],
        cases: [{ chapterId: "ch3", caseId: "bow_animation" }, { chapterId: "ch3", caseId: "lab3-bow-explorer" }],
      },
      {
        id: "deep-2",
        title: "经典网络结构",
        summary: "LeNet-5 到 ResNet 的演进主线：小卷积核堆叠、Inception 多尺度与残差连接。",
        task: "逐层浏览网络结构，说出每个阶段解决的关键问题。",
        input: "经典 CNN 结构配置",
        output: "层组成、特征图尺寸与创新点说明",
        core: ["卷积与池化堆叠", "多尺度并行结构", "残差连接"],
        concepts: ["感受野", "参数共享", "梯度退化"],
        metrics: ["网络深度", "参数量"],
        prerequisites: ["deep-1"],
        cases: [
          { chapterId: "ch3", caseId: "cnn_structure" },
          { chapterId: "ch3", caseId: "lab3-lenet-draw" },
        ],
      },
      {
        id: "deep-3",
        title: "训练与评估",
        summary: "用训练曲线判断收敛，用混淆矩阵定位错误类别，用模型对比权衡精度与开销。",
        task: "先训练一个模型，再解释曲线分叉与混淆矩阵中的主要错误类型。",
        input: "数据集与模型超参数",
        output: "训练曲线、混淆矩阵、错误样例与模型对比",
        core: ["前向与反向传播", "损失与准确率统计", "混淆矩阵分析", "多模型对比"],
        concepts: ["过拟合", "召回率", "Top-1/Top-5", "参数量"],
        metrics: ["Loss", "准确率", "召回率", "参数量"],
        prerequisites: ["deep-2"],
        cases: [
          { chapterId: "ch3", caseId: "training_curve" },
          { chapterId: "ch3", caseId: "confusion_gallery" },
          { chapterId: "ch3", caseId: "model_compare" },
        ],
      },
      {
        id: "deep-4",
        title: "特征表示",
        summary: "把高维特征降维可视化，判断类别是否在表示空间中可分。",
        task: "对比 PCA 与 t-SNE，解释两种降维方式的差异。",
        input: "分类模型提取的特征",
        output: "二维嵌入散点图",
        core: ["特征提取", "线性/非线性降维", "按类别着色"],
        concepts: ["PCA", "t-SNE", "类别分离"],
        metrics: ["样本数量", "类别数量", "降维方法"],
        prerequisites: ["deep-3"],
        cases: [{ chapterId: "ch3", caseId: "feature_embedding" }],
      },
    ],
  },
  {
    id: "recognition-segmentation",
    title: "识别与分割",
    description: "面向像素级与目标级任务：先分割出区域，再定位并识别目标。",
    levels: [
      {
        id: "seg-1",
        title: "传统分割方法",
        summary: "K-Means、阈值与 SLIC 从颜色或灰度相似性出发划分区域，是理解分割任务的起点。",
        task: "比较聚类、阈值与超像素三种思路，说明它们各自适合的场景。",
        input: "示例图像与分割参数",
        output: "分割色块、二值掩码、超像素边界与叠加图",
        core: ["像素聚类", "阈值判定", "超像素划分", "掩码叠加"],
        concepts: ["簇数 K", "全局/自适应阈值", "超像素", "透明度"],
        metrics: ["实际迭代", "前景占比", "超像素数量"],
        prerequisites: ["base-4"],
        cases: [
          { chapterId: "ch4", caseId: "kmeans_seg" },
          { chapterId: "ch4", caseId: "threshold_compare" },
          { chapterId: "ch4", caseId: "slic_demo" },
          { chapterId: "ch4", caseId: "mask_overlay" },
          { chapterId: "ch4", caseId: "lab4-meanshift" },
          { chapterId: "ch4", caseId: "lab4-slic-player" },
          { chapterId: "ch4", caseId: "morphology_ops" },
        ],
      },
      {
        id: "seg-2",
        title: "边缘检测",
        summary: "Canny 用平滑、梯度、非极大值抑制与双阈值四步得到单像素宽边缘，Hough 再把边缘点投票成直线。",
        task: "调整双阈值与 σ，解释边缘断裂与噪声增多的原因；观察累加器峰值如何对应图像直线。",
        input: "示例图像与阈值参数",
        output: "四阶段中间图、最终边缘图与 Hough 直线参数",
        core: ["高斯平滑", "梯度幅值与方向", "非极大值抑制", "双阈值连接", "参数空间投票"],
        concepts: ["梯度", "双阈值", "边缘连接", "Hough 参数空间"],
        metrics: ["强边缘像素", "边缘占比", "直线峰值投票"],
        prerequisites: ["seg-1"],
        cases: [
          { chapterId: "ch4", caseId: "canny_steps" },
          { chapterId: "ch4", caseId: "lab4-canny-steps" },
          { chapterId: "ch2", caseId: "hough_transform" },
        ],
      },
      {
        id: "seg-3",
        title: "分割网络结构",
        summary: "FCN 全卷积与上采样、U-Net 编解码跳连、DeepLab 空洞卷积与 ASPP。",
        task: "画出 FCN 与 U-Net 的结构差异，说明跳连的作用。",
        input: "分割网络结构示意",
        output: "编码器-解码器与多尺度上下文结构",
        core: ["全卷积化", "上采样恢复分辨率", "同层跳连", "空洞卷积"],
        concepts: ["密集预测", "感受野", "ASPP"],
        metrics: ["上采样倍数", "空洞率"],
        prerequisites: ["seg-2"],
        cases: [
          { chapterId: "ch4", caseId: "seg_structure" },
          { chapterId: "ch4", caseId: "onnx_segment" },
          { chapterId: "ch4", caseId: "segformer_infer" },
          { chapterId: "ch4", caseId: "lab4-transpose-conv" },
          { chapterId: "ch4", caseId: "sam_prompt" },
        ],
      },
      {
        id: "det-1",
        title: "检测基础",
        summary: "边界框表示、IoU 与 NMS 是检测任务的三块基石。",
        task: "完成框格式换算，计算两框 IoU，并解释 NMS 的抑制过程。",
        input: "边界框坐标与 IoU 阈值",
        output: "框格式、IoU 数值与抑制后的保留框",
        core: ["坐标格式换算", "交集/并集面积", "按得分排序抑制"],
        concepts: ["xyxy/xywh", "IoU", "NMS"],
        metrics: ["IoU", "保留框数量"],
        prerequisites: ["seg-1"],
        cases: [
          { chapterId: "ch5", caseId: "box_format" },
          { chapterId: "ch5", caseId: "iou_calc" },
          { chapterId: "ch5", caseId: "nms_steps" },
        ],
      },
      {
        id: "det-2",
        title: "检测流程与结果",
        summary: "两阶段与单阶段检测的流程差异，以及检测结果后处理与可视化。",
        task: "对比 R-CNN 系列与 YOLO，调整阈值观察检测框数量变化。",
        input: "示例图像与置信度/NMS 阈值",
        output: "候选框、最终检测框与类别统计",
        core: ["候选区域生成", "网格回归", "置信度过滤", "NMS 后处理"],
        concepts: ["两阶段检测", "单阶段检测", "锚框", "置信度"],
        metrics: ["候选框", "最终保留", "被抑制数量"],
        prerequisites: ["det-1"],
        cases: [
          { chapterId: "ch5", caseId: "two_stage_flow" },
          { chapterId: "ch5", caseId: "yolo_grid" },
          { chapterId: "ch5", caseId: "detect_overlay" },
          { chapterId: "ch5", caseId: "onnx_detect" },
          { chapterId: "ch5", caseId: "yolo_infer" },
          { chapterId: "ch5", caseId: "lab5-yolo-decode" },
          { chapterId: "ch5", caseId: "lab5-letterbox" },
          { chapterId: "ch5", caseId: "lab5-nms-lab" },
          { chapterId: "ch5", caseId: "traditional_detect_lab" },
          { chapterId: "ch5", caseId: "detr_match_lab" },
          { chapterId: "ch5", caseId: "anomaly_detect_lab" },
          { chapterId: "ch5", caseId: "realtime_detect" },
        ],
      },
    ],
  },
  {
    id: "recognition-frontier",
    title: "识别与前沿",
    description: "从生物特征识别、人脸嵌入、人体动作识别到目标跟踪，并延伸到多目视觉与视觉问答。",
    levels: [
      {
        id: "rec-1",
        title: "识别模式与生物特征",
        summary: "注册、1:1 验证与 1:N 辨识是识别系统的三种基本模式，生物特征各有取舍。",
        task: "说明三种模式的判定逻辑，并从四个维度比较指纹、虹膜与人脸。",
        input: "识别流程与生物特征对比",
        output: "模式流程图与特征对比结论",
        core: ["注册建库", "距离阈值判定", "最近邻辨识", "特征属性比较"],
        concepts: ["1:1 验证", "1:N 辨识", "唯一性", "稳定性"],
        metrics: ["距离阈值", "误接受率"],
        prerequisites: ["det-2"],
        cases: [
          { chapterId: "ch6", caseId: "recognition_modes" },
          { chapterId: "ch6", caseId: "biometric_compare" },
        ],
      },
      {
        id: "rec-2",
        title: "虹膜归一化",
        summary: "把环形虹膜按极坐标展开为固定尺寸矩形，消除瞳孔缩放的影响。",
        task: "调整瞳孔半径与展开高度，观察归一化结果的变化。",
        input: "眼部图像与内外圆参数",
        output: "展开后的虹膜矩形",
        core: ["定位内外圆", "极坐标采样", "尺寸归一化"],
        concepts: ["极坐标展开", "形变归一化"],
        metrics: ["瞳孔半径", "展开高度"],
        prerequisites: ["rec-1"],
        cases: [{ chapterId: "ch6", caseId: "iris_norm" }],
      },
      {
        id: "rec-3",
        title: "人脸识别",
        summary: "关键点对齐减少姿态差异，嵌入空间让同类聚拢、异类推远，距离阈值决定接受与否。",
        task: "观察对齐效果与嵌入分布，调节距离阈值解释误接受与拒真。",
        input: "人脸图像、关键点与距离阈值",
        output: "对齐结果、嵌入散点与匹配判定",
        core: ["五点对齐", "嵌入映射", "Triplet/角度间隔", "距离阈值判定"],
        concepts: ["人脸对齐", "嵌入空间", "Triplet Loss", "阈值"],
        metrics: ["距离阈值", "同类/异类距离"],
        prerequisites: ["rec-2"],
        cases: [
          { chapterId: "ch6", caseId: "face_align" },
          { chapterId: "ch6", caseId: "face_embedding" },
          { chapterId: "ch6", caseId: "distance_match" },
        ],
      },
      {
        id: "action-1",
        title: "人体动作识别",
        summary: "从视频时空特征到姿态驱动：区分动作识别与动作定位，对比 2D 帧级与 3D 时空卷积两条路线。",
        task: "用运动能量沙盘对比三种定位范式的候选与 IoU，并解释 3D 卷积为何能建模帧间时序。",
        input: "合成运动能量信号与卷积核配置",
        output: "三种范式的候选区间、逐段最佳 IoU 与时空感受野对比",
        core: ["识别 vs 定位", "时空兴趣点与词袋", "3D 卷积感受野", "候选区间 IoU 评估"],
        concepts: ["UCF101/Kinetics", "STIP", "C3D/I3D", "BSN", "AlphaPose"],
        metrics: ["候选区间数", "最佳 IoU", "召回@0.5", "时间/空间感受野"],
        prerequisites: ["rec-3"],
        cases: [
          { chapterId: "ch6-action", caseId: "temporal_action_localization" },
          { chapterId: "ch6-action", caseId: "conv3d_receptive" },
        ],
      },
      {
        id: "track-1",
        title: "目标跟踪",
        summary: "卡尔曼滤波预测目标状态，匹配算法把检测框关联成轨迹；SOT 用 Success/AUC 评价单目标定位质量。",
        task: "观察预测轨迹与观测点的偏差，调节噪声参数解释滤波的平滑作用，并解读 Success 曲线与 AUC。",
        input: "逐帧目标中心点与噪声参数、仿真真值/预测轨迹",
        output: "预测轨迹、滤波后轨迹、误差曲线与 Success/AUC 指标",
        core: ["状态预测", "观测更新", "轨迹关联", "Success/AUC", "误差统计"],
        concepts: ["卡尔曼滤波", "预测与校正", "MOT", "ID 切换", "OTB 指标"],
        metrics: ["位置 RMSE", "AUC", "SR@0.5", "Precision@20px"],
        prerequisites: ["action-1"],
        cases: [
          { chapterId: "ch7", caseId: "tracking_kalman" },
          { chapterId: "ch7", caseId: "sot_metric_lab" },
          { chapterId: "ch7", caseId: "meanshift_lab" },
          { chapterId: "ch7", caseId: "siam_kcf_lab" },
          { chapterId: "ch7", caseId: "mot_assoc_lab" },
        ],
      },
      {
        id: "geo-1",
        title: "运动估计与相机标定",
        summary: "用光流估计帧间运动、用棋盘格标定相机内参与畸变，是多目几何与三维重建的前置基础。",
        task: "调节金字塔层数观察光流残差收敛与末端误差变化，查看标定内参与重投影误差热力图。",
        input: "两帧运动图像 / 多姿态棋盘格",
        output: "光流向量场、残差曲线、内参与畸变参数、重投影误差",
        core: ["亮度恒常假设", "金字塔迭代 LK", "针孔模型", "重投影误差最小化"],
        concepts: ["光流", "金字塔", "内参矩阵", "径向畸变", "LM 优化"],
        metrics: ["平均位移", "末端误差", "RMS 重投影误差", "fx/fy/cx/cy"],
        prerequisites: ["track-1"],
        cases: [
          { chapterId: "ch7", caseId: "flow_constraint" },
          { chapterId: "ch7", caseId: "optical_flow_lk" },
          { chapterId: "ch8", caseId: "camera_calibration" },
        ],
      },
      {
        id: "stereo-1",
        title: "多目视觉与深度",
        summary: "双目相机用视差反推深度；块匹配在代价体中寻找最优视差，真实输入需先校正且不提供真值误差。",
        task: "调整窗口、代价函数与基线，观察视差图、有效占比与探针代价曲线的变化。",
        input: "合成或已校正的左右目图像、窗口与相机参数",
        output: "视差图、有效掩码、深度伪彩色图与探针代价曲线",
        core: ["立体校正", "块代价", "WTA", "左右一致性", "深度换算"],
        concepts: ["针孔模型", "基线", "视差", "对极几何"],
        metrics: ["有效视差占比", "视差 MAE（仅合成）", "深度范围"],
        prerequisites: ["geo-1"],
        cases: [
          { chapterId: "ch8", caseId: "stereo_depth" },
          { chapterId: "ch8", caseId: "block_matching" },
          { chapterId: "ch8", caseId: "epipolar_geometry" },
          { chapterId: "ch8", caseId: "triangulation" },
          { chapterId: "ch8", caseId: "depth_sensor_lab" },
        ],
      },
      {
        id: "vqa-1",
        title: "视觉问答与图文对齐",
        summary: "把图像与问题映射到同一语义空间，用相似度检索答案，是图文多模态的基础范式。",
        task: "选择不同问题，观察各类别激活强度与最终答案的变化。",
        input: "场景标签向量与问题选项",
        output: "类别激活柱状图与相似度最高的答案",
        core: ["图像特征表示", "问题特征表示", "余弦相似度", "答案选择"],
        concepts: ["ViT", "CLIP", "图文对齐", "零样本分类"],
        metrics: ["相似度", "候选类别数"],
        prerequisites: ["stereo-1"],
        cases: [{ chapterId: "ch9", caseId: "vqa_pipeline" }, { chapterId: "ch9", caseId: "clip_alignment" }],
      },
      {
        id: "pose-1",
        title: "人体姿态与骨架",
        summary: "用热图回归定位 17 个关键点并连成骨架，是动作识别、人机交互与运动分析的基础。",
        task: "切换单人/多人模型与置信度阈值，观察关键点、骨骼连线与动作概率的变化。",
        input: "图片、摄像头画面或预设样本",
        output: "17 关键点骨架、置信度表与动作概率条",
        core: ["图像缩放", "热图预测", "峰值解码", "骨架拓扑"],
        concepts: ["MoveNet", "自顶向下", "自底向上", "COCO 关键点"],
        metrics: ["推理延迟", "人数", "关键点置信度"],
        prerequisites: ["vqa-1"],
        cases: [{ chapterId: "ch10", caseId: "pose_lab" }, { chapterId: "ch10", caseId: "pose_heatmap_lab" }],
      },
      {
        id: "gen-1",
        title: "GAN 生成与对抗训练",
        summary: "生成器把低维潜变量映射为图像，判别器判断真假，两者交替训练逼近数据分布。",
        task: "拖动二维潜变量、回放逐轮样本与 loss，观察模式坍塌与 G/D 交替更新。",
        input: "二维潜变量、场景与训练轮次",
        output: "4×4 生成样本网格、G/D loss 与结构高亮",
        core: ["潜变量采样", "转置卷积生成", "真假判别", "交替训练"],
        concepts: ["DCGAN", "极小极大博弈", "模式坍塌", "潜变量插值"],
        metrics: ["loss_g", "loss_d", "D(real)", "D(fake)"],
        prerequisites: ["pose-1"],
        cases: [{ chapterId: "ch11", caseId: "gan_lab" }, { chapterId: "ch11", caseId: "vae_latent_lab" }],
      },
    ],
  },
];

export const learningLevels: (LearningLevel & { worldId: string; worldTitle: string })[] =
  learningWorlds.flatMap((world) =>
    world.levels.map((level) => ({ ...level, worldId: world.id, worldTitle: world.title })),
  );

export function findLevel(levelId: string) {
  return learningLevels.find((level) => level.id === levelId);
}

export function levelCaseIds(level: LearningLevel): string[] {
  return level.cases.map((item) => item.caseId);
}

/** 世界主题：编号、副标题、主色（供 SVG 使用）与一组 Tailwind 类名。 */
export interface WorldStyle {
  code: string;
  caption: string;
  desc: string;
  accent: string;
  icon: string;
  cardClass: string;
  chipClass: string;
  textClass: string;
}

export const worldStyles: Record<string, WorldStyle> = {
  foundations: {
    code: "WORLD 01",
    caption: "像素、卷积与传统特征",
    desc: "从灰度、卷积到边缘与特征，建立视觉算法的第一层直觉。",
    accent: "#3b82f6",
    icon: "◧",
    cardClass:
      "border-sky-100 from-sky-50/80 via-white to-white dark:border-sky-900/40 dark:from-sky-950/40 dark:via-slate-900 dark:to-slate-900",
    chipClass: "bg-sky-50 text-sky-700 dark:bg-sky-900/30 dark:text-sky-300",
    textClass: "text-sky-600 dark:text-sky-300",
  },
  "deep-vision": {
    code: "WORLD 02",
    caption: "从传统分类到 CNN 训练",
    desc: "从 BoW、SVM 到 CNN，理解网络如何从数据中学到表征。",
    accent: "#10b981",
    icon: "◈",
    cardClass:
      "border-emerald-100 from-emerald-50/80 via-white to-white dark:border-emerald-900/40 dark:from-emerald-950/40 dark:via-slate-900 dark:to-slate-900",
    chipClass: "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300",
    textClass: "text-emerald-600 dark:text-emerald-300",
  },
  "recognition-segmentation": {
    code: "WORLD 03",
    caption: "分割、检测与识别",
    desc: "把像素组织成物体与语义，串起分割、检测与识别的完整链路。",
    accent: "#8b5cf6",
    icon: "◎",
    cardClass:
      "border-violet-100 from-violet-50/80 via-white to-white dark:border-violet-900/40 dark:from-violet-950/40 dark:via-slate-900 dark:to-slate-900",
    chipClass: "bg-violet-50 text-violet-700 dark:bg-violet-900/30 dark:text-violet-300",
    textClass: "text-violet-600 dark:text-violet-300",
  },
  "recognition-frontier": {
    code: "WORLD 04",
    caption: "识别、跟踪与多模态",
    desc: "人脸、跟踪、多目与多模态，走向真实场景与最新模型。",
    accent: "#f59e0b",
    icon: "◭",
    cardClass:
      "border-amber-100 from-amber-50/80 via-white to-white dark:border-amber-900/40 dark:from-amber-950/40 dark:via-slate-900 dark:to-slate-900",
    chipClass: "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300",
    textClass: "text-amber-600 dark:text-amber-300",
  },
};

/** 关卡类型与难度：demo 为机制演示，real 为真实推理/训练。 */
export type LevelKind = "demo" | "real";

export interface LevelMeta {
  kind: LevelKind;
  stars: number;
}

export const levelMeta: Record<string, LevelMeta> = {
  "base-1": { kind: "demo", stars: 2 },
  "base-2": { kind: "demo", stars: 2 },
  "base-3": { kind: "demo", stars: 3 },
  "base-4": { kind: "real", stars: 3 },
  "base-5": { kind: "demo", stars: 2 },

  "deep-1": { kind: "demo", stars: 2 },
  "deep-2": { kind: "demo", stars: 3 },
  "deep-3": { kind: "real", stars: 5 },
  "deep-4": { kind: "real", stars: 3 },

  "seg-1": { kind: "demo", stars: 2 },
  "seg-2": { kind: "demo", stars: 2 },
  "seg-3": { kind: "real", stars: 4 },
  "det-1": { kind: "demo", stars: 2 },
  "det-2": { kind: "real", stars: 4 },

  "rec-1": { kind: "demo", stars: 2 },
  "rec-2": { kind: "demo", stars: 3 },
  "rec-3": { kind: "demo", stars: 4 },
  "action-1": { kind: "demo", stars: 3 },
  "track-1": { kind: "real", stars: 4 },
  "stereo-1": { kind: "real", stars: 3 },
  "vqa-1": { kind: "demo", stars: 3 },
  "pose-1": { kind: "real", stars: 4 },
  "gen-1": { kind: "real", stars: 4 },
};

export function findWorldOfLevel(levelId: string): LearningWorld | undefined {
  return learningWorlds.find((world) => world.levels.some((level) => level.id === levelId));
}
