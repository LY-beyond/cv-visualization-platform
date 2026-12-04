import { useEffect, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";

interface TimelineEvent {
  year: string;
  title: string;
  tag: string;
  detail: string;
}

const EVENTS: TimelineEvent[] = [
  { year: "1959", title: "感受野发现", tag: "生物学启发", detail: "Hubel 与 Wiesel 发现猫视觉皮层神经元只对局部区域刺激响应，为卷积的局部感受野思想奠定基础。" },
  { year: "1963", title: "Roberts 边缘检测", tag: "早期算子", detail: "Roberts 用 2×2 差分算子提取边缘，标志计算机视觉从图像处理走向自动分析。" },
  { year: "1980", title: "Neocognitron", tag: "卷积雏形", detail: "Fukushima 提出层级化的 Neocognitron，用简单细胞与复杂细胞交替结构实现位移不变识别。" },
  { year: "1989", title: "LeNet 与反向传播", tag: "CNN 落地", detail: "LeCun 将卷积网络与反向传播结合用于手写邮编识别，形成现代 CNN 的基本结构。" },
  { year: "1999", title: "SIFT 特征", tag: "手工特征", detail: "Lowe 提出尺度不变特征变换，在尺度、旋转与部分光照变化下保持稳定，成为匹配与拼接的经典方法。" },
  { year: "2001", title: "Viola-Jones 人脸检测", tag: "实时检测", detail: "积分图 + Haar 特征 + AdaBoost 首次实现普通硬件上的实时人脸检测。" },
  { year: "2006", title: "HOG 行人检测", tag: "梯度描述", detail: "Dalal 与 Triggs 提出方向梯度直方图，配合 SVM 在行人检测上取得突破。" },
  { year: "2012", title: "AlexNet", tag: "深度学习爆发", detail: "AlexNet 在 ImageNet 上将 Top-5 错误率大幅降至 15.3%，GPU 训练与 ReLU、Dropout 成为标配。" },
  { year: "2015", title: "ResNet 残差网络", tag: "超深网络", detail: "残差连接缓解梯度消失，使上百层的网络可稳定训练，ImageNet Top-5 错误率降至约 3.6%。" },
  { year: "2017", title: "Mask R-CNN", tag: "统一检测分割", detail: "在 Faster R-CNN 上增加掩码分支与 RoIAlign，同时完成检测、分类与实例分割。" },
  { year: "2020", title: "ViT 视觉 Transformer", tag: "新范式", detail: "把图像切分为 patch 序列输入 Transformer，在大规模数据上取得与 CNN 相当甚至更优的效果。" },
];

const ERAS = [
  { id: "bio", label: "生物学启发", from: 1959, to: 1985, chip: "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300" },
  { id: "hand", label: "手工特征", from: 1986, to: 2011, chip: "bg-sky-50 text-sky-700 dark:bg-sky-900/30 dark:text-sky-300" },
  { id: "deep", label: "深度学习", from: 2012, to: 2019, chip: "bg-violet-50 text-violet-700 dark:bg-violet-900/30 dark:text-violet-300" },
  { id: "foundation", label: "注意力与新范式", from: 2020, to: 2100, chip: "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300" },
] as const;

export type TimelineEra = (typeof ERAS)[number];

/** 按年份把里程碑归入四个发展阶段（用于分段高亮与说明）。 */
export function timelineEra(year: string): TimelineEra {
  const value = Number(year);
  return ERAS.find((era) => value >= era.from && value <= era.to) ?? ERAS[ERAS.length - 1];
}

export function Timeline({ meta }: { meta: CaseMeta }) {
  const [selected, setSelected] = useState(EVENTS.length - 1);
  const event = EVENTS[selected];
  const era = timelineEra(event.year);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const nodeRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const total = EVENTS.length;
  const inset = 50 / total;
  const step = 100 / (total - 1);

  // 选中里程碑后把它滚到可视区中央（窄屏时间轴可横向滚动）
  useEffect(() => {
    const container = scrollRef.current;
    const node = nodeRefs.current[selected];
    if (!container || !node) return;
    const target = node.offsetLeft - container.clientWidth / 2 + node.offsetWidth / 2;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    container.scrollTo({ left: Math.max(0, target), behavior: reduce ? "auto" : "smooth" });
  }, [selected]);

  return (
    <CaseFrame meta={meta}>
      <div className="rounded-2xl border border-slate-200 bg-gradient-to-br from-white via-white to-brand-50/50 p-4 dark:border-slate-700 dark:from-slate-900 dark:via-slate-900 dark:to-brand-900/10">
        <div className="flex flex-wrap items-center gap-2">
          <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">发展脉络</p>
          {ERAS.map((item) => (
            <span
              key={item.id}
              className={`rounded-full px-2 py-0.5 text-[10px] transition-opacity ${
                item.id === era.id ? item.chip : "bg-slate-100 text-slate-400 dark:bg-slate-800 dark:text-slate-500"
              }`}
            >
              {item.label}
            </span>
          ))}
          <span className="ml-auto font-mono text-[11px] text-slate-400">共 {total} 个里程碑</span>
        </div>

        <div ref={scrollRef} className="scrollbar-none mt-1 overflow-x-auto pb-1">
          <div className="relative min-w-[860px]">
            {/* 底轨 + 已完成进度 + 当前段流动虚线 */}
            <div
              className="pointer-events-none absolute top-[40px] h-[3px] rounded-full bg-slate-200 dark:bg-slate-700"
              style={{ left: `${inset}%`, right: `${inset}%` }}
            >
              <div
                className="h-full rounded-full bg-gradient-to-r from-brand-400 via-brand-500 to-brand-600 transition-[width] duration-300 ease-out"
                style={{ width: `${(selected / (total - 1)) * 100}%` }}
              />
              {selected > 0 && (
                <span
                  className="timeline-flow absolute top-0 h-full rounded-full"
                  style={{ left: `${(selected - 1) * step}%`, width: `${step}%` }}
                />
              )}
            </div>

            <div className="flex items-start">
              {EVENTS.map((item, index) => {
                const active = index === selected;
                const passed = index < selected;
                return (
                  <button
                    key={item.year}
                    ref={(node) => {
                      nodeRefs.current[index] = node;
                    }}
                    type="button"
                    onClick={() => setSelected(index)}
                    aria-pressed={active}
                    className="group relative flex flex-1 flex-col items-center px-0.5"
                  >
                    <span
                      className={`font-mono text-[11px] leading-4 transition-colors ${
                        active ? "font-semibold text-brand-600 dark:text-brand-300" : "text-slate-400"
                      }`}
                    >
                      {item.year}
                    </span>
                    <span className="relative mt-2 flex h-8 w-full items-center justify-center">
                      {active && <span className="timeline-halo absolute h-8 w-8 rounded-full bg-brand-500/40" />}
                      <span
                        className={`relative z-10 flex h-8 w-8 items-center justify-center rounded-full border-2 transition-all duration-200 ${
                          active
                            ? "scale-110 border-brand-600 bg-brand-600 text-white shadow-[0_0_0_5px_rgba(51,133,251,0.16)]"
                            : passed
                              ? "border-brand-400 bg-white text-brand-500 dark:bg-slate-900"
                              : "border-slate-300 bg-white text-slate-300 group-hover:border-brand-400 group-hover:text-brand-400 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-600"
                        }`}
                      >
                        <span className="h-2 w-2 rounded-full bg-current" />
                      </span>
                    </span>
                    <span
                      className={`mt-2 line-clamp-2 text-center text-[11px] leading-tight transition-colors ${
                        active
                          ? "font-medium text-brand-700 dark:text-brand-300"
                          : "text-slate-500 group-hover:text-brand-600 dark:text-slate-400 dark:group-hover:text-brand-300"
                      }`}
                    >
                      {item.title}
                    </span>
                    <span
                      className={`mt-1 rounded-full px-1.5 py-0.5 text-[10px] ${
                        active
                          ? "bg-brand-600/10 text-brand-700 dark:bg-brand-400/15 dark:text-brand-300"
                          : "bg-slate-100 text-slate-400 dark:bg-slate-800 dark:text-slate-500"
                      }`}
                    >
                      {item.tag}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      <div
        key={event.year}
        className="timeline-card-in rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-700 dark:bg-slate-900"
      >
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-lg font-semibold text-brand-600 dark:text-brand-300">{event.year}</span>
          <span className="text-sm font-semibold text-slate-800 dark:text-slate-100">{event.title}</span>
          <span className="badge bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-300">{event.tag}</span>
          <span className={`rounded-full px-2 py-0.5 text-[10px] ${era.chip}`}>{era.label}</span>
          <span className="ml-auto font-mono text-[11px] text-slate-400">
            {selected + 1} / {total}
          </span>
        </div>
        <p className="mt-2 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{event.detail}</p>
        <div className="mt-3 flex items-center justify-between gap-2">
          <p className="text-[11px] leading-relaxed text-slate-400">
            生物学启发 → 手工特征 → 深度学习 → 注意力与多任务统一
          </p>
          <div className="flex shrink-0 gap-2">
            <button
              type="button"
              onClick={() => setSelected((index) => Math.max(0, index - 1))}
              disabled={selected === 0}
              className="rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] text-slate-600 transition-colors hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
            >
              上一个
            </button>
            <button
              type="button"
              onClick={() => setSelected((index) => Math.min(total - 1, index + 1))}
              disabled={selected === total - 1}
              className="rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] text-slate-600 transition-colors hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
            >
              下一个
            </button>
          </div>
        </div>
      </div>
    </CaseFrame>
  );
}

interface Dimension {
  name: string;
  traditional: string;
  deep: string;
  note: string;
}

const DIMENSIONS: Dimension[] = [
  { name: "数据需求", traditional: "小样本即可工作", deep: "通常需要大量标注数据", note: "传统方法依靠人工设计的先验，几百张图也能起步；深度学习依赖数据规模，但可用预训练与数据增强缓解。" },
  { name: "特征来源", traditional: "人工设计（SIFT、HOG、LBP）", deep: "端到端自动学习", note: "特征工程需要领域知识且难以迁移；深度网络从数据中逐层学习边缘、纹理到语义。" },
  { name: "硬件成本", traditional: "CPU 即可运行", deep: "训练依赖 GPU", note: "传统算法计算量小、部署轻量；深度模型训练成本高，但推理可在边缘设备量化部署。" },
  { name: "可解释性", traditional: "较强，每步有明确含义", deep: "较弱，多为黑盒", note: "传统流程可逐环节排查；深度模型常用 Grad-CAM 等可视化手段辅助解释。" },
  { name: "泛化能力", traditional: "换场景往往需要重新调参", deep: "数据充足时跨场景能力更强", note: "传统特征对光照、视角变化敏感；深度模型借助大规模预训练获得更好的迁移能力。" },
  { name: "典型代表", traditional: "SIFT、HOG、SVM、BoW", deep: "AlexNet、ResNet、ViT", note: "两类方法并非完全替代：小数据、强实时、可解释场景中传统方法仍有价值。" },
];

export function MethodCompare({ meta }: { meta: CaseMeta }) {
  const [selected, setSelected] = useState(0);
  const dimension = DIMENSIONS[selected];

  return (
    <CaseFrame meta={meta}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[560px] text-sm">
          <thead>
            <tr className="border-b border-slate-200 text-left text-xs text-slate-400 dark:border-slate-700">
              <th className="py-2 pr-3 font-medium">对比维度</th>
              <th className="px-3 py-2 font-medium">传统方法</th>
              <th className="px-3 py-2 font-medium">深度学习方法</th>
            </tr>
          </thead>
          <tbody>
            {DIMENSIONS.map((item, index) => (
              <tr
                key={item.name}
                onClick={() => setSelected(index)}
                className={[
                  "cursor-pointer border-b border-slate-100 transition-colors dark:border-slate-800",
                  index === selected ? "bg-brand-50 dark:bg-brand-900/30" : "hover:bg-slate-50 dark:hover:bg-slate-800/60",
                ].join(" ")}
              >
                <td className="py-2 pr-3 font-medium text-slate-700 dark:text-slate-200">{item.name}</td>
                <td className="px-3 py-2 text-slate-600 dark:text-slate-300">{item.traditional}</td>
                <td className="px-3 py-2 text-slate-600 dark:text-slate-300">{item.deep}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900">
        <p className="text-sm font-medium text-slate-800 dark:text-slate-100">{dimension.name}</p>
        <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{dimension.note}</p>
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
        <div className="rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-700">
          <p className="text-xs text-slate-400">适合传统方法</p>
          <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-300">样本少、算力受限、需要可解释的工业与嵌入式场景</p>
        </div>
        <div className="rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-700">
          <p className="text-xs text-slate-400">适合深度学习方法</p>
          <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-300">数据充足、场景复杂、追求端到端精度的任务</p>
        </div>
      </div>
    </CaseFrame>
  );
}

interface Application {
  name: string;
  detail: string;
  pipeline: string[];
  /** 论文配图（本地静态资源，来自下方 source 指向的论文）。 */
  image?: string;
  /** 配图说明：图中展示的内容。 */
  figureNote?: string;
  /** 图片出处论文。 */
  source?: { title: string; venue: string; url: string };
}

interface GalleryCategory {
  id: string;
  name: string;
  summary: string;
  applications: Application[];
}

const CATEGORIES: GalleryCategory[] = [
  {
    id: "industry",
    name: "工业质检",
    summary: "替代人工目检，追求高召回与稳定节拍。",
    applications: [
      {
        name: "表面缺陷检测",
        detail: "检测划痕、脏污、凹陷等缺陷，通常结合分割网络定位缺陷区域。",
        pipeline: ["线阵相机采集", "ROI 裁剪", "分割模型", "缺陷分类与复判"],
        image: "/gallery/surface-defect.jpg",
        figureNote:
          "MVTec AD 数据集示例：每行左侧绿框为正常件，右侧红框为缺陷件，红色轮廓标出像素级缺陷区域（榛子裂纹、金属法兰划伤、地毯编织缺损）。",
        source: {
          title: "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
          venue: "CVPR 2019",
          url: "https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html",
        },
      },
      {
        name: "装配完整性检查",
        detail: "判断零件是否漏装、错装，常用检测与关键点定位配合规则校验。",
        pipeline: ["固定工位成像", "目标检测", "位置规则判断", "剔除与报警"],
        image: "/gallery/assembly-check.png",
        figureNote:
          "先拍摄无缺陷的基准装配件，再与当前装配件做变化检测，网络输出错误定位掩码，高亮缺失的零件区域。",
        source: {
          title: "Find the Assembly Mistakes: Error Segmentation for Industrial Applications",
          venue: "ECCV 2024 VISION Workshop",
          url: "https://arxiv.org/abs/2408.12945",
        },
      },
      {
        name: "字符识别 OCR",
        detail: "识别喷码、铭牌与包装文字，需处理低对比度与曲面形变。",
        pipeline: ["图像矫正", "文本检测", "字符识别", "结果校验"],
        image: "/gallery/ocr.png",
        figureNote:
          "CRNN 结构：输入文字图经卷积得到特征序列，再由双向 LSTM 逐帧预测字符，最后用 CTC 转录成字符串。",
        source: {
          title: "An End-to-End Trainable Neural Network for Image-based Sequence Recognition (CRNN)",
          venue: "IEEE TPAMI 2017",
          url: "https://arxiv.org/abs/1507.05717",
        },
      },
    ],
  },
  {
    id: "traffic",
    name: "智能交通",
    summary: "面向道路场景的检测、跟踪与结构化分析。",
    applications: [
      {
        name: "车牌识别",
        detail: "定位车牌、矫正透视并识别字符，是卡口与停车场的基础能力。",
        pipeline: ["车辆检测", "车牌定位", "透视矫正", "字符识别"],
        image: "/gallery/license-plate.png",
        figureNote:
          "端到端车牌识别网络：CNN 提取特征后由 RPN 产生车牌候选框，RoI 池化后分流到检测分支（回归框）与识别分支（RNN 输出字符序列）。",
        source: {
          title: "Towards End-to-End Car License Plates Detection and Recognition with Deep Neural Networks",
          venue: "IEEE T-ITS 2019",
          url: "https://arxiv.org/abs/1709.08828",
        },
      },
      {
        name: "行人车辆检测",
        detail: "为自动驾驶与辅助驾驶提供感知结果，需兼顾精度与实时性。",
        pipeline: ["多尺度特征", "检测头预测", "NMS 后处理", "跟踪与预测"],
        image: "/gallery/pedestrian-detection.jpg",
        figureNote:
          "CityPersons 数据集示例（上）与单一检测模型在 Caltech、KITTI、ETH、INRIA 四个基准上的行人框结果（下），体现跨数据集泛化。",
        source: {
          title: "CityPersons: A Diverse Dataset for Pedestrian Detection",
          venue: "CVPR 2017",
          url: "https://arxiv.org/abs/1702.05693",
        },
      },
      {
        name: "交通流量统计",
        detail: "通过多目标跟踪统计车流、车速与排队长度。",
        pipeline: ["目标检测", "多目标跟踪", "越线计数", "统计报表"],
        image: "/gallery/traffic-counting.jpg",
        figureNote:
          "MOT16 基准序列示例：夜间商业街俯视画面中，行人与车辆被逐一框出并分配轨迹编号，是检测+跟踪+计数的标准评测数据。",
        source: {
          title: "MOT16: A Benchmark for Multi-Object Tracking",
          venue: "arXiv 技术报告 2016（MOT Challenge 官方基准）",
          url: "https://arxiv.org/abs/1603.00831",
        },
      },
    ],
  },
  {
    id: "security",
    name: "安防监控",
    summary: "大范围、非配合场景下的身份与行为分析。",
    applications: [
      {
        name: "人脸识别",
        detail: "抓拍人脸后对齐、提特征并与底库比对，用于门禁与布控。",
        pipeline: ["人脸检测", "关键点对齐", "特征提取", "1:N 比对"],
        image: "/gallery/face-recognition.png",
        figureNote:
          "ArcFace 的四类损失几何对比：Triplet/Tuplet 只做局部样本比较，ArcFace 与 sub-center ArcFace 在角度空间里与类中心做全局比较，类内更紧、类间更可分。",
        source: {
          title: "ArcFace: Additive Angular Margin Loss for Deep Face Recognition",
          venue: "CVPR 2019 / TPAMI 2021",
          url: "https://arxiv.org/abs/1801.07698",
        },
      },
      {
        name: "行为分析",
        detail: "识别跌倒、攀爬、聚集等异常行为，降低人工值守压力。",
        pipeline: ["人体检测", "姿态估计", "时序建模", "告警"],
        image: "/gallery/behavior-analysis.png",
        figureNote:
          "SlowFast 双通路结构：Slow 通路低帧率抓取语义与外观，Fast 通路高帧率抓取运动，侧向连接把快通路特征注入慢通路后融合输出动作类别。",
        source: {
          title: "SlowFast Networks for Video Recognition",
          venue: "ICCV 2019",
          url: "https://arxiv.org/abs/1812.03982",
        },
      },
      {
        name: "周界入侵检测",
        detail: "在划定区域内检测人员或车辆闯入，需抑制树叶晃动等误报。",
        pipeline: ["背景建模", "目标检测", "区域判断", "告警推送"],
        image: "/gallery/perimeter-intrusion.png",
        figureNote:
          "多段监控视频上不同背景建模/变化检测算法的前景掩码对比：首行原始帧、次行人工标注真值，其余为各算法结果，白色区域即被判为运动目标的前景。",
        source: {
          title: "How Far Can You Get By Combining Change Detection Algorithms?",
          venue: "ICIAP 2017",
          url: "https://arxiv.org/abs/1505.02921",
        },
      },
    ],
  },
  {
    id: "consumer",
    name: "消费级应用",
    summary: "手机与智能硬件中的高频视觉能力。",
    applications: [
      {
        name: "人脸解锁",
        detail: "结构光或 ToF 采集深度信息，配合活体检测防止照片攻击。",
        pipeline: ["深度成像", "人脸检测", "活体判断", "特征比对"],
        image: "/gallery/face-unlock.png",
        figureNote:
          "人脸反欺骗综述中的两类要素：上半部分是并联/串联接入识别系统的方案，下半部分列出打印、重放、纸质面具、树脂面具、人偶以及眼镜/化妆/纹身等攻击类型。",
        source: {
          title: "Deep Learning for Face Anti-Spoofing: A Survey",
          venue: "IEEE TPAMI 2023",
          url: "https://arxiv.org/abs/2106.14948",
        },
      },
      {
        name: "拍照增强",
        detail: "夜景降噪、超分辨率与语义分割协同提升成像质量。",
        pipeline: ["多帧对齐", "降噪融合", "语义分割", "局部增强"],
        image: "/gallery/photo-enhancement.png",
        figureNote:
          "三联对比：左为 ISO 8000 直接拍摄几乎全黑，中为 ISO 409600 长曝光的高噪偏色结果，右为从原始传感器数据恢复出的清晰书架，书脊文字可读。",
        source: {
          title: "Learning to See in the Dark",
          venue: "CVPR 2018",
          url: "https://arxiv.org/abs/1805.01934",
        },
      },
      {
        name: "AR 滤镜",
        detail: "实时跟踪人脸关键点，把虚拟素材稳定贴合到面部。",
        pipeline: ["人脸检测", "关键点跟踪", "姿态估计", "渲染合成"],
        image: "/gallery/ar-filter.jpg",
        figureNote:
          "MediaPipe Face Mesh 在单张人脸上输出的 468 点三角网格，眼周与唇部网格更密集，是 AR 滤镜贴合五官的基础表示。",
        source: {
          title: "Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs",
          venue: "arXiv 预印本 2019（Google Research）",
          url: "https://arxiv.org/abs/1907.06724",
        },
      },
    ],
  },
];

export function ApplicationGallery({ meta }: { meta: CaseMeta }) {
  const [categoryId, setCategoryId] = useState(CATEGORIES[0].id);
  const [active, setActive] = useState(0);
  const category = CATEGORIES.find((item) => item.id === categoryId) ?? CATEGORIES[0];
  const application = category.applications[Math.min(active, category.applications.length - 1)];

  return (
    <CaseFrame meta={meta}>
      <div className="flex flex-wrap gap-2">
        {CATEGORIES.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => {
              setCategoryId(item.id);
              setActive(0);
            }}
            className={[
              "rounded-full border px-3.5 py-1.5 text-sm transition-colors",
              item.id === categoryId
                ? "border-brand-600 bg-brand-600 text-white"
                : "border-slate-200 bg-white text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300",
            ].join(" ")}
          >
            {item.name}
          </button>
        ))}
      </div>
      <p className="text-xs text-slate-500 dark:text-slate-400">{category.summary}</p>

      <div className="grid gap-3 md:grid-cols-3">
        {category.applications.map((item, index) => (
          <button
            key={item.name}
            type="button"
            onClick={() => setActive(index)}
            className={[
              "overflow-hidden rounded-xl border text-left transition-colors",
              index === active
                ? "border-brand-500 bg-brand-50 dark:border-brand-700 dark:bg-brand-900/30"
                : "border-slate-200 bg-white hover:border-brand-300 dark:border-slate-700 dark:bg-slate-900",
            ].join(" ")}
          >
            {item.image && (
              <img
                src={item.image}
                alt={`${item.name}：论文配图`}
                loading="lazy"
                className="h-24 w-full border-b border-slate-100 bg-slate-50 object-cover dark:border-slate-800 dark:bg-slate-800"
              />
            )}
            <span className="block p-3">
              <span className="block text-sm font-medium text-slate-800 dark:text-slate-100">{item.name}</span>
              <span className="mt-1 line-clamp-2 block text-xs text-slate-500 dark:text-slate-400">{item.detail}</span>
            </span>
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900">
        <div className="grid gap-4 md:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
          {application.image && (
            <figure className="overflow-hidden rounded-lg border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-950">
              <img
                src={application.image}
                alt={`${application.name}：论文配图`}
                loading="lazy"
                className="w-full bg-white object-contain"
              />
              <figcaption className="border-t border-slate-100 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:border-slate-800 dark:text-slate-400">
                {application.figureNote}
                {application.source && (
                  <a
                    href={application.source.url}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="mt-1 block text-brand-600 hover:underline dark:text-brand-300"
                  >
                    图源：{application.source.title}（{application.source.venue}）↗
                  </a>
                )}
              </figcaption>
            </figure>
          )}
          <div>
            <p className="text-sm font-medium text-slate-800 dark:text-slate-100">{application.name}</p>
            <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">{application.detail}</p>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              {application.pipeline.map((step, index) => (
                <div key={step} className="flex items-center gap-2">
                  <span className="rounded-lg bg-slate-100 px-2.5 py-1.5 text-xs text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    {step}
                  </span>
                  {index < application.pipeline.length - 1 && <span className="text-slate-300">→</span>}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </CaseFrame>
  );
}
