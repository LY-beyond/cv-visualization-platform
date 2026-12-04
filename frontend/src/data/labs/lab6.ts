import { labAsset, type LabMeta } from "./types";

/**
 * 实验六 · 目标检测与人脸分析。
 * 数值一律取自《计算机视觉实验六报告》与项目练习 metrics.json / ablation.json 原文，并标注来源。
 */
export const lab6: LabMeta = {
  id: "lab6",
  title: "上机实验六 · 目标检测与人脸分析",
  date: "2026-11",
  cover: labAsset("lab6/images/retinaface_vis.jpg"),
  tags: ["滑动窗口", "Viola–Jones", "MTCNN", "FaceNet", "RetinaFace", "ArcFace", "关键点对齐", "开集识别"],
  summary:
    "从传统滑窗检测到深度人脸识别的完整链条：滑窗 + HOG + 线性 SVM 车辆检测、Viola–Jones 级联人脸检测、FaceNet/MTCNN 身份识别、RetinaFace CPU 推理，以及选做的 RetinaFace + ArcFace 端到端人脸识别与关键点对齐消融实验。",
  goals: [
    "理解滑动窗口、积分图、Haar-like 特征、AdaBoost 与级联分类器构成的传统检测框架。",
    "掌握人脸检测（MTCNN / RetinaFace）、关键点几何对齐、特征嵌入（FaceNet / ArcFace）与距离比对的深度识别链路。",
    "在 CPU 环境复现 RetinaFace 推理，量化检测数量与推理耗时。",
    "通过选做项目与消融实验，验证关键点对齐对识别精度的决定性作用。",
  ],
  sections: [
    {
      id: "overview",
      title: "实验概览",
      paragraphs: [
        "实验包含四个练习与一个选做项目，覆盖传统与深度学习两条技术路线：练习一用滑动窗口 + HOG + 线性 SVM 做车辆检测，练习二复现 Viola–Jones 级联人脸检测，练习三运行 FaceNet + MTCNN 做身份识别，练习四在 CPU 上复现 RetinaFace 单阶段人脸检测，项目练习把 RetinaFace 检测与 ArcFace 嵌入串成端到端识别系统并用消融实验验证关键点对齐的价值。",
        "实践安排：练习二本地完成兼容修复后转云端 GPU 全量训练；练习三、练习四在本机实跑复现。所有关键数字取自实验报告原文并标注来源，两轮独立复测结果逐位一致。",
      ],
    },
    {
      id: "practice1",
      title: "练习一 · 滑动窗口与模板匹配车辆检测",
      caseIds: ["detect_overlay"],
      bullets: [
        "特征：YUV 颜色空间、HOG 15 方向、8 像素/单元、2×2 单元/块、空间分箱 32×32、颜色直方图 32 桶（报告练习一·三·3）。",
        "特征向量 11,988 维、训练 1.47 秒、图块测试集准确率 99.02%（README 参考值 97.89%）（报告练习一·四）。",
        "滑窗尺度 1.0/1.3/1.4/1.6/1.8/2.0/1.9、步长 2 cells、搜索带 y 400~556；热力图累加 → 阈值筛选 → 连通区域合并（报告练习一·三·4）。",
        "导出 test_result.mp4（42.5 秒）与 result.mp4（24 分 57 秒）（报告练习一·三·5）。",
      ],
    },
    {
      id: "practice2",
      title: "练习二 · Viola–Jones 级联人脸检测",
      bullets: [
        "数据：Yearbook 37,921 张人脸 + Stanford Backgrounds 715 张背景；五类 Haar 特征共 24,976 个候选（报告练习二·三·3）。",
        "单特征基线 Precision 0.758 / recall 0.94；加权求和 + 积分图后（阈值 1.1、极性 −1）P 0.81 / R 0.94 / FPR 0.22（报告练习二·四）。",
        "三阶段级联：弱分类器 2/10/25 个，Precision 0.91→0.97→0.98，FPR 0.11→0.03→0.02（报告练习二·四 表 1）。",
        "Solvay 合影级联漏斗：候选框 11,365 → 1,525 → 750，约 6.6% 走完全部三级；本项目未做 NMS 合并，750 个候选以重叠框形式分布（报告练习二·四）。引导书示例值（12,689/975/141）因随机采样与环境差异而不同，报告已注明不应作唯一判断标准。",
        "实跑采用 EINSTEIN_POS=(55,200)，与引导书原文 (73, 207) 不一致，以报告实跑值为准（报告练习二·三·3）。",
      ],
    },
    {
      id: "practice3",
      title: "练习三 · FaceNet 特征嵌入身份识别",
      caseIds: ["face_align", "distance_match"],
      bullets: [
        "环境：Python 3.6.2 + TensorFlow 1.7.0 CPU，模型为 VGGFace2 训练的 20180402-114759 预训练权重。",
        "单人比对：Anthony_Hopkins_0001↔0002 同人欧氏距离 0.7742，距离矩阵对角线为 0 且非对角对称相等（报告练习三·四 表 2）。",
        "多人脸检测：dlib 三人合照样图经 MTCNN（--image_size 160 --margin 44 --detect_multiple_faces True）输出 3 张 160×160 裁剪；终端统计 Total number of images: 1 / successfully aligned: 3（报告练习三·四）。",
        "裁剪框坐标（左/上/右/下）：group_0 (96,29,227,184)、group_1 (314,48,459,212)、group_2 (206,62,330,217)；两轮独立复测逐位一致（报告练习三·四 表 3）。",
      ],
    },
    {
      id: "practice4",
      title: "练习四 · RetinaFace CPU 推理",
      caseIds: ["nms_steps", "iou_calc"],
      bullets: [
        "环境：Python 3.10 + PyTorch 2.14.1+cpu；MobileNet0.25 主干 + FPN + SSH，权重加载 Missing keys: 0 / Used keys: 300。",
        "输入 1024×624（棒球场观众席）：置信度>0.02 且 NMS 后候选框 167 个，置信度≥0.6 的可视化人脸 26 张（报告练习四·四）。",
        "26 张人脸置信度区间 0.7707~0.9996、平均 0.9664；其中 ≥0.99 的 16 张；5 关键点在侧脸与戴帽目标上基本正确（报告练习四·四）。",
        "本机 100 次前向推理平均 0.043 秒（最快 0.0285s / 最慢 0.1119s），与引导书「约 0.03 秒」同量级（报告练习四·四）。",
      ],
    },
    {
      id: "project",
      title: "项目练习（选做）· RetinaFace + ArcFace 端到端人脸识别",
      caseIds: ["face_embedding"],
      bullets: [
        "流水线五环节：RetinaFace 检测（置信度阈值 0.6、NMS 阈值 0.4）→ 关键点相似变换对齐到 112×112 ArcFace 五点模板 → ArcFace 嵌入（MobileFaceNet 骨干，512 维 L2 归一化）→ 图库余弦比对 → 阈值开集判定（报告项目练习 1.）。",
        "协议：LFW 120 个身份每人前 2 张（第 1 张注册、第 2 张同人探针）+ 40 个库外身份冒名探针，共 280 张，全部成功无漏检（报告项目练习 2.）。",
        "耗时：检测+对齐平均 0.49 秒/张、嵌入平均 0.03 秒/张（metrics.json：493.6ms / 31.2ms）；与练习四 0.043s 的差异来自先验框构建与后处理开销（报告项目练习 3.）。",
        "检索：rank-1 = 120/120 = 100%；同人相似度 0.618±0.106，异己最高分 0.180±0.036，两组分布无交叠；阈值 0.279 时同人全部通过、冒名全部拒绝，EER = 0，阈值 0.28~0.40 区间均保持同样效果（报告项目练习 3. + metrics.json）。",
        "检索示例：探针与 Aaron Peirsol 相似度 0.770，第二名仅 0.154，排序裕度 0.616（报告项目练习 3.）。",
        "消融实验：把关键点对齐换成直接按检测框裁剪缩放后，rank-1 从 100% 降到 83.3%，同人相似度 0.618→0.420，异己最高分 0.279→0.460，EER 恶化到 25.4%（报告项目练习 表 4 + ablation.json）。",
        "讨论：LFW 库小、任务相对容易，rank-1 100% 有水分；跨年龄/跨域大规模场景还需人脸质量评估、多帧融合与难例挖掘（报告项目练习 4.）。",
      ],
    },
    {
      id: "summary",
      title: "总结与讨论",
      bullets: [
        "级联分类器「先粗后精」：前级快速排除大部分背景窗口，后级精细判定，速度与精度的权衡样板。",
        "开集识别必须设置拒识阈值：库外身份若只取最近邻必然误判，阈值 0.279 恰好高于异己最高分 0.2787。",
        "对齐决定精度：ArcFace 训练数据按五点模板对齐，去掉对齐 rank-1 相差 16.7 个百分点。",
        "检测→对齐→嵌入→比对是一条完整可复现链条，练习二/三/四分别贡献其中一环。",
      ],
    },
  ],
  charts: [
    {
      sectionId: "practice2",
      title: "Viola–Jones 级联候选漏斗（Solvay 合影）",
      source: "实验六报告 练习二·四（引导书示例值因随机采样而不同）",
      kind: "bar",
      data: {
        categories: ["第一阶段", "第二阶段", "第三阶段"],
        series: [{ name: "剩余候选框", values: [11365, 1525, 750] }],
        unit: "个",
      },
    },
    {
      sectionId: "practice2",
      title: "级联三阶段指标",
      source: "实验六报告 练习二·四 表 1",
      kind: "bar",
      data: {
        categories: ["第一阶段（2 个）", "第二阶段（10 个）", "第三阶段（25 个）"],
        series: [
          { name: "Precision", values: [0.91, 0.97, 0.98] },
          { name: "FPR", values: [0.11, 0.03, 0.02] },
        ],
      },
    },
    {
      sectionId: "practice4",
      title: "RetinaFace CPU 推理统计",
      source: "实验六报告 练习四·四",
      kind: "table",
      data: {
        columns: ["指标", "数值"],
        rows: [
          ["输入图像", "1024×624"],
          ["候选框（置信度>0.02 + NMS）", "167 个"],
          ["可视化人脸（置信度≥0.6）", "26 张"],
          ["置信度区间", "0.7707 ~ 0.9996"],
          ["平均置信度", "0.9664"],
          ["置信度≥0.99 的人脸", "16 张"],
          ["100 次推理平均耗时", "0.043 秒"],
        ],
      },
    },
    {
      sectionId: "project",
      title: "关键点对齐消融（rank-1 与 EER）",
      source: "实验六报告 项目练习 表 4 + ablation.json",
      kind: "bar",
      data: {
        categories: ["关键点对齐", "直接按框裁剪"],
        series: [
          { name: "rank-1（%）", values: [100, 83.3] },
          { name: "EER（%）", values: [0, 25.4] },
        ],
        unit: "%",
      },
    },
    {
      sectionId: "project",
      title: "相似度分布与阈值",
      source: "metrics.json（同人 120 对 / 异己 40 对）",
      kind: "table",
      data: {
        columns: ["配置", "rank-1", "同人相似度", "异己最高分", "EER"],
        rows: [
          ["关键点相似变换对齐", "120/120（100%）", "0.618 ± 0.106", "0.2787", "0%"],
          ["直接按框裁剪缩放", "100/120（83.3%）", "0.420 ± 0.149", "0.4598", "25.4%"],
        ],
      },
    },
  ],
  gallery: [
    { sectionId: "practice3", src: labAsset("lab6/images/group_input.jpg"), caption: "dlib 三人合照样图（2008_002506.jpg，MTCNN 多人脸检测输入）" },
    { sectionId: "practice3", src: labAsset("lab6/images/anthony_0001.jpg"), caption: "Anthony_Hopkins_0001.jpg——距离矩阵 0.7742 的比对输入之一" },
    { sectionId: "practice3", src: labAsset("lab6/images/anthony_0002.jpg"), caption: "Anthony_Hopkins_0002.jpg——同人第二张输入" },
    { sectionId: "practice3", src: labAsset("lab6/images/mtcnn_group_0.png"), caption: "MTCNN 裁剪 group_0.png（160×160，框 (96,29,227,184)）" },
    { sectionId: "practice3", src: labAsset("lab6/images/mtcnn_group_1.png"), caption: "MTCNN 裁剪 group_1.png（160×160，框 (314,48,459,212)）" },
    { sectionId: "practice3", src: labAsset("lab6/images/mtcnn_group_2.png"), caption: "MTCNN 裁剪 group_2.png（160×160，框 (206,62,330,217)）" },
    { sectionId: "project", src: labAsset("lab6/images/det_vis.png"), caption: "RetinaFace 检测框 + 5 关键点可视化（LFW 样例）" },
    { sectionId: "project", src: labAsset("lab6/images/align_0.png"), caption: "关键点相似变换对齐样例 1（112×112 ArcFace 五点模板）" },
    { sectionId: "project", src: labAsset("lab6/images/align_1.png"), caption: "关键点相似变换对齐样例 2" },
    { sectionId: "project", src: labAsset("lab6/images/align_2.png"), caption: "关键点相似变换对齐样例 3" },
    { sectionId: "project", src: labAsset("lab6/images/align_3.png"), caption: "关键点相似变换对齐样例 4" },
    { sectionId: "project", src: labAsset("lab6/images/fig_pipeline.png"), caption: "报告图 17：检测 → 对齐 → 嵌入 → 比对流水线结构图" },
    { sectionId: "project", src: labAsset("lab6/images/fig_scores.png"), caption: "报告图 18：同人/异己相似度分布直方图（阈值 0.28）与检索示例" },
    { sectionId: "practice4", src: labAsset("lab6/images/retinaface_vis.jpg"), caption: "RetinaFace CPU 推理输出：26 张人脸 + 5 关键点（置信度 0.7707~0.9996）" },
  ],
  thoughtQuestions: [
    { q: "距离矩阵为什么关于主对角线对称，对角线为什么是 0？", a: "欧氏距离满足 d(a,b)=d(b,a) 的对称性；同一张图与自己比较距离为 0。实跑矩阵 0.7742 出现在非对角对称位置（报告练习三·四 表 2）。" },
    { q: "待测人不在图库中，只取最近邻会发生什么？", a: "会被强行归类为库内最相似身份造成误接受。需要距离/相似度阈值做开集拒识——项目练习中阈值 0.279 恰好高于 40 个冒名探针的最高分 0.2787，实现全部拒绝（报告练习三思考题 + metrics.json）。" },
    { q: "为什么去掉关键点对齐后 rank-1 从 100% 掉到 83.3%？", a: "ArcFace 训练数据按五点模板对齐，模型只认标准姿态输入；直接裁剪缩放保留了姿态差异，同人相似度整体下移（0.618→0.420）且异己分布上移（最高分 0.279→0.460），两组分数开始交叠，EER 恶化到 25.4%（报告项目练习 4. + ablation.json）。" },
    { q: "增加弱分类器数量，Precision/recall/FPR 一定持续改善吗？", a: "不一定。存在边际递减与过拟合风险：第一阶段从 1 个弱分类器到 2 个时 recall 反而从 0.98 降到 0.86；级联各阶段分工不同，指标并非单调改善（报告练习二·四 表 1 与思考题 2）。" },
    { q: "RetinaFace 的置信度阈值与 NMS 阈值如何权衡误检、漏检与重复框？", a: "置信度阈值过低（本实验用 0.02 统计候选）会保留大量背景框，提高到 0.6 才用于可视化；NMS 阈值决定重叠框去重强度。26 张可视化人脸中含背景小脸与遮挡脸，小目标漏检是单阶段检测器的固有难点（报告练习四·四 与思考题 3）。" },
  ],
};
