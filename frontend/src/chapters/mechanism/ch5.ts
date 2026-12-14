import type { MechanismContent } from "./types";

/** 第 5 章 目标检测 */
export const ch5Mechanism: MechanismContent = [
  {
    id: "detection-basics",
    title: "检测的基本语言：框、IoU、锚框与 NMS",
    takeaway: "所有检测器无论新旧，都要回答三个问题：框怎么表示、候选从哪来、重复框怎么去。",
    pipeline: ["边界框表示", "候选生成", "类别 + 回归预测", "按置信度排序", "NMS 去重"],
    paragraphs: [
      "边界框有两种等价格式：xyxy（左上/右下角点）与 xywh（中心点 + 宽高），YOLO 系列用后者、多数评估工具用前者，换算只是简单的代数。IoU（交并比）= 交集面积 / 并集面积，是框匹配的通用度量：预测与真值 IoU ≥ 0.5 记为检出（PASCAL 标准），更严格的 COCO 以 0.5~0.95 每 0.05 一档计算平均 AP。",
      "候选框从哪来区分了检测器的代际：滑动窗口穷举所有位置尺度（低效但完备）；选择性搜索用层次化区域合并产生约 2000 个类无关候选（R-CNN 采用）；锚框在特征图每个位置预设若干长宽比的参考框，网络学习对锚框的偏移修正（Faster R-CNN/YOLOv2-v3）；anchor-free 路线直接在每个位置/中心点回归边界（FCOS、CenterNet、DETR 系），免去了锚框超参数。",
      "NMS（非极大值抑制）解决「一个物体多个重复框」：按置信度降序排序，取最高分框保留，删除与其 IoU 超阈值（典型 0.5）的其余框，再在剩余框中重复。它简单有效但有两个先天缺陷——遮挡场景中两个真实重叠物体会被误删其一；且与网络训练解耦（后处理不可导）。Soft-NMS 以衰减分数代替删除缓解前者，端到端检测器（DETR 系）则干脆取消 NMS，用集合预测天然去重。",
    ],
    formulas: [
      {
        name: "交并比",
        expression: "IoU = area(A ∩ B) / area(A ∪ B)",
        latex: "\\text{IoU} = \\frac{|A \\cap B|}{|A \\cup B|}",
        note: "框匹配的基本度量，也是 NMS 与正负样本划分依据。",
      },
      {
        name: "NMS 抑制规则",
        expression: "若 IoU(box_i, box_best) > 阈值，则丢弃 box_i",
        latex: "\\text{if } \\text{IoU}(b_i, b_{\\text{best}}) > T \\ \\text{then drop } b_i",
        note: "按置信度排序逐个保留最高分框。",
      },
    ],
    sources: [
      { label: "Everingham et al., The PASCAL Visual Object Classes Challenge, IJCV 2010", note: "IoU 0.5 检出标准与 mAP 评价的来源" },
      { label: "Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014", note: "多档 IoU 的现代检测评价标准" },
    ],
  },
  {
    id: "traditional-detection",
    title: "传统检测器：从级联分类器到可变形部件",
    takeaway: "深度学习之前的检测器已经建立了「特征 → 分类器 → 后处理」的完整框架，只是每一环都靠人工设计。",
    pipeline: ["滑动窗口", "手工特征（Haar/HOG）", "级联 / SVM 分类", "候选合并", "NMS"],
    paragraphs: [
      "Viola-Jones（2001）是人脸检测的第一个实时系统，三项创新层层加速：Haar-like 特征用黑白矩形差近似「眼睛比脸颊暗」等先验，积分图让任意矩形和的计算降为 4 次查表；AdaBoost 从数万候选特征中挑出最有判别力的少数并加权组合成强分类器；级联结构把强分类器排成漏斗——前几层用极廉价的特征快速排除 90%+ 的非人脸窗口，只有通过全部层级的窗口才进入昂贵的精细判定。这套「级联漏斗」思想至今仍在工业高速检测中服役。",
      "DPM（Deformable Part Model，2010）把物体表示为「根滤波器 + 可变形部件」：根滤波器捕捉整体轮廓，多个部件滤波器捕捉局部（如人脸的眼睛、鼻子），部件位置用弹簧模型约束——能量函数 = 部件匹配得分 − 形变惩罚。检测时用距离变换高效求最优部件布局，配合难例挖掘与 HOG 特征，是 2010~2012 年 VOC 检测榜单的统治者。",
      "选择性搜索（2013）虽是 R-CNN 的组件，但本身是传统方法的集大成：用层次化区域合并（颜色/纹理/尺寸相似性）生成约 2000 个类无关候选框，用「召回率高」换取后续分类器逐框判定。它的存在证明了传统候选生成与现代分类器的兼容性——这也正是 R-CNN 的历史意义所在。",
    ],
    sources: [
      {
        label: "Viola, Jones, Robust Real-Time Face Detection, IJCV 2004",
        note: "Haar 特征 + 积分图 + AdaBoost + 级联的完整体系",
      },
      {
        label: "Felzenszwalb et al., Object Detection with Discriminatively Trained Part Based Models, IEEE TPAMI 2010",
        note: "DPM 系统论文",
      },
      {
        label: "Uijlings et al., Selective Search for Object Recognition, IJCV 2013",
        note: "层次化候选区域生成",
      },
    ],
  },
  {
    id: "rcnn-series",
    title: "R-CNN 四部曲：两阶段检测的进化",
    takeaway: "从「候选框逐个裁图送 CNN」到「共享特征图 + RPN 端到端」，两阶段检测器的每一步进化都在消除重复计算。",
    pipeline: ["候选区域生成", "共享骨干提特征", "RoI 对齐取区域特征", "分类 + 框回归", "NMS"],
    paragraphs: [
      "R-CNN（2014）证明「CNN 特征 + SVM 分类」远胜手工特征：用选择性搜索出约 2000 个候选框，每个候选框裁剪缩放到 227×227 后独立过 CNN 提特征，再送 SVM 分类与框回归。缺陷显而易见——2000 个框 × 每框一次 CNN 前向，推理一张图数十秒；且候选裁剪与 CNN 训练完全割裂。",
      "Fast R-CNN（2015）把整图只过一次 CNN，候选框直接在共享特征图上取区域特征（RoI Pooling 把不规则候选池化成固定尺寸），分类与回归合入单网络多任务损失（softmax 交叉熵 + Smooth L1）。速度提升百倍；RoIAlign（Mask R-CNN，2017）进一步用双线性插值消除 RoI Pooling 的量化误差，掩码预测精度提升显著。RoIAlign 至今仍是实例分割的标准组件。",
      "Faster R-CNN（2015）补上最后的短板：候选不再来自选择性搜索，而由 RPN（Region Proposal Network）在特征图上滑窗生成——每个位置预设 k 个锚框，RPN 学习「锚框是否含物体 + 物体的偏移量」，与检测头共享骨干特征、端到端联合训练。至此「候选生成 + 区域分类」两阶段全部网络化，VOC/COCO 精度成为多年标杆。Mask R-CNN 在此之上加一条逐像素掩码分支与 FPN 多尺度骨干，构成实例分割的通用框架。",
    ],
    figures: [
      {
        src: "/assets/course/ch5/ch5-rcnn.jpg",
        caption: "R-CNN 系列两阶段检测流程",
        explanation:
          "课件图对比了四代 R-CNN 的数据流：R-CNN 每个候选独立裁图过 CNN（重复计算最多）；Fast R-CNN 整图一次前向后在特征图上取 RoI；Faster R-CNN 的候选改由 RPN 生成并共享特征；Mask R-CNN 增加 RoIAlign 与掩码分支。箭头的粗细大致对应计算量与信息流。",
      },
      {
        src: "/assets/course/ch5/ch5-two-stage.jpg",
        caption: "两阶段检测结构演进",
        explanation:
          "课件图纵向梳理了两阶段范式的演进脉络：从「外部候选 + 独立 CNN」到「共享骨干 + RPN + 多任务头」。观察每代结构图的特征图流向可以发现一条主线——让候选生成与区域分类看到同样的特征，减少一切冗余计算。",
      },
    ],
    sources: [
      {
        label: "Girshick et al., Rich feature hierarchies for accurate object detection (R-CNN), CVPR 2014",
        note: "R-CNN 原始论文",
        link: "https://arxiv.org/abs/1311.2524",
      },
      {
        label: "Girshick, Fast R-CNN, ICCV 2015",
        note: "共享特征 + RoI Pooling + 多任务损失",
        link: "https://arxiv.org/abs/1504.08083",
      },
      {
        label: "Ren et al., Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks, NeurIPS 2015",
        note: "RPN 与端到端两阶段检测",
        link: "https://arxiv.org/abs/1506.01497",
      },
      {
        label: "He et al., Mask R-CNN, ICCV 2017",
        note: "RoIAlign 与实例分割扩展",
        link: "https://arxiv.org/abs/1703.06870",
      },
    ],
  },
  {
    id: "yolo",
    title: "YOLO 与单阶段检测：一次前向出所有框",
    takeaway: "单阶段检测把「候选生成 + 分类」合并成一次密集预测，牺牲一点小目标精度换取数量级的速度提升。",
    pipeline: ["整图过骨干", "网格划分", "每格预测框 + 类别", "置信度过滤", "NMS"],
    paragraphs: [
      "YOLOv1（2016）把检测变成回归：图像划分为 S×S 网格，每个网格预测 B 个框（中心点、宽高、置信度）与类别概率，一次前向同时输出所有物体的框与类别。因为每个物体由其中心所在网格负责，网络看到全图上下文，背景误检率远低于两阶段方法；速度达到实时（45 FPS）。代价是小目标与密集物体精度不足——每格只预测固定个数物体，相邻小物体会互相竞争。",
      "YOLOv2/v3 逐步补齐短板：v2 引入锚框与多尺度训练、BN 等工程改进；v3 用 FPN 式多尺度检测头（三个分辨率的特征图各自负责不同大小物体，小目标由大特征图负责）、Darknet-53 骨干与残差连接，从此 YOLO 系在保持实时的同时精度接近两阶段。SSD（2016）与 YOLO 同期，用多尺度特征图各配不同长宽比锚框，验证了「多尺度密集预测」的通用性。",
      "从 v3 之后 YOLO 的演进进入「工程竞赛」阶段：v4/v5/v8/YOLO11 等版本陆续引入 CSP 骨干、解耦头、无锚框回归、更优的数据增强与标签分配（SimOTA）。课程模型卡中的 YOLOv8/YOLO11 没有正式论文但已是工业事实标准，其演进逻辑——每一代都在「骨干、颈部、头部、损失」四个部位上做增量优化——本身就是理解现代检测工程的最佳教材。",
    ],
    figures: [
      {
        src: "/assets/course/ch5/ch5-yolov3.jpg",
        caption: "YOLOv3 网络结构与多尺度检测头",
        explanation:
          "课件图展示 YOLOv3 的骨干（Darknet-53，含残差连接）与三个尺度的检测头：13×13、26×26、52×52 特征图分别负责大、中、小目标。每个检测头独立输出框与类别预测，最后合并做 NMS。「大图管小目标」的多尺度分工是所有现代检测器的标配。",
      },
    ],
    sources: [
      {
        label: "Redmon et al., You Only Look Once: Unified, Real-Time Object Detection, CVPR 2016",
        note: "YOLOv1 原始论文",
        link: "https://arxiv.org/abs/1506.02640",
      },
      {
        label: "Liu et al., SSD: Single Shot MultiBox Detector, ECCV 2016",
        note: "多尺度单阶段检测的另一代表作",
        link: "https://arxiv.org/abs/1512.02325",
      },
      {
        label: "Redmon, Farhadi, YOLOv3: An Incremental Improvement, arXiv 2018",
        note: "多尺度检测头与残差骨干",
        link: "https://arxiv.org/abs/1804.02767",
      },
    ],
  },
  {
    id: "detr",
    title: "DETR 与实时端到端检测：告别锚框与 NMS",
    takeaway: "把检测建模成「集合预测」问题，用查询向量与二分图匹配直接输出不重复的框——第三代检测器由此确立。",
    pipeline: ["骨干特征", "Transformer 编码器全局建模", "固定数量查询向量解码", "集合预测框 + 类别", "二分图匹配训练"],
    paragraphs: [
      "DETR（2020）把检测重构为集合到集合的翻译：固定 N 个可学习的「对象查询」（object query）输入 Transformer 解码器，每个查询与图像特征交互后输出一个框与类别；训练时用匈牙利算法把 N 个预测与真值一一最优匹配（未匹配的预测输出「无物体」类），一对一的约束天然消除了重复框——NMS 就此消失。骨干 + 编码器的全局自注意力让查询可以「看到」全图上下文。",
      "DETR 的问题是收敛慢（500 epoch）与小目标弱（单尺度特征）。后续工作分两路改进：Deformable DETR 用可变形注意力只采样少量关键点，把注意力从 O(N²) 降到近线性、加速收敛十倍；RT-DETR（CVPR 2024）用混合编码器（骨干内高效跨尺度融合 + 解码器内查询-图像交互）与 IoU 感知查询选择，首次把端到端检测做到实时并超越同级 YOLO。",
      "最新的两条演化线：D-FINE 把框回归从「直接坐标」改为「细粒度分布回归」（预测边界的不确定性分布，可逐层细化）；DEIM 用更密集的匹配策略减少训练轮数。它们与 YOLOv12/v13（引入注意力与超图关联）共同回答着同一个问题——端到端范式的实时性上限在哪里。平台的 two_stage_flow 与 yolo_grid 案例分别演示了两阶段与网格预测机制。",
    ],
    sources: [
      {
        label: "Carion et al., End-to-End Object Detection with Transformers (DETR), ECCV 2020",
        note: "集合预测 + 二分图匹配的开山之作",
        link: "https://arxiv.org/abs/2005.12872",
      },
      {
        label: "Zhao et al., DETRs Beat YOLOs on Real-time Object Detection (RT-DETR), CVPR 2024",
        note: "实时端到端检测",
        link: "https://arxiv.org/abs/2304.08069",
      },
      {
        label: "Peng et al., D-FINE: Redefine IOU-based Object Detection Framework, arXiv 2024",
        note: "细粒度分布回归",
        link: "https://arxiv.org/abs/2410.13842",
      },
      {
        label: "Zhang et al., DEIM: DETR with Improved Matching, arXiv 2024",
        note: "更优匹配策略加速训练",
        link: "https://arxiv.org/abs/2412.04234",
      },
    ],
  },
  {
    id: "anomaly-detection",
    title: "工业异常检测：只有正常样本的检测分支",
    takeaway: "工业质检的常态是「只有良品图」——异常检测学会正常长什么样，任何偏离即视为缺陷。",
    pipeline: ["预训练骨干提特征", "构建正常样本记忆库", "推理时最近邻检索", "异常图 + 分数", "阈值判定"],
    paragraphs: [
      "与传统检测「有缺陷标注才能训练」不同，工业异常检测（MVTec AD 基准）通常只有良品样本。PatchCore 的方案是把「异常」定义为「离正常很远」：用预训练网络的局部特征块为所有良品图构建记忆库（coreset 采样压缩），推理时对输入图的每个特征块在记忆库中找最近邻，距离即异常分数、逐块拼成异常热图。它无需任何缺陷样本即可达到接近监督方法的精度，是 MVTec AD 长期的榜首。",
      "WinCLIP 借多模态之力做零样本：利用 CLIP 的图文对齐，用「flawless / damaged / with defect」等文本提示分别与图像（及其滑动窗口）计算相似度，正常提示得分高即良品；加上少量正常样本的参考记忆后（few-shot）精度进一步提升，完全不需要缺陷标注。",
      "AdaptCLIP 把这条路线推到「可插拔」：冻结的 CLIP 视觉编码器旁挂一个轻量适配器，用「交替式适配」让适配器学习「正常长什么样」，同一套结构跨产品域迁移。三条路线对应三种标注预算——零标注（WinCLIP）、正常样本（PatchCore）、少量跨域适配（AdaptCLIP），正好构成工业落地的选择谱系。",
    ],
    sources: [
      {
        label: "Roth et al., Towards Total Recall in Industrial Anomaly Detection (PatchCore), CVPR 2022",
        note: "记忆库 + 最近邻的异常检测代表作",
        link: "https://arxiv.org/abs/2106.08265",
      },
      {
        label: "Jeong et al., WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation, CVPR 2023",
        note: "利用 CLIP 做零/少样本异常检测",
        link: "https://arxiv.org/abs/2303.14814",
      },
      {
        label: "Zhang et al., AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection, arXiv 2025",
        note: "可插拔的跨域异常检测",
        link: "https://arxiv.org/abs/2505.09926",
      },
      {
        label: "MVTec AD 数据集",
        note: "工业异常检测标准基准",
        link: "https://www.mvtec.com/company/research/datasets/mvtec-ad",
      },
    ],
  },
];
