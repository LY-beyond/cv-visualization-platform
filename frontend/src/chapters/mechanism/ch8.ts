import type { MechanismContent } from "./types";

/** 第 8 章 多目视觉 */
export const ch8Mechanism: MechanismContent = [
  {
    id: "stereo-geometry",
    title: "双目成像几何：视差反算深度",
    takeaway: "「同一个点、两个视角」的水平位移（视差）与深度成反比——Z = f·B/d 是双目视觉的全部几何核心。",
    pipeline: ["左右相机同步成像", "校正到同一水平线", "水平搜索同名点", "计算视差 d", "Z = f·B/d 换算深度"],
    paragraphs: [
      "两台相机光心间距为基线 B，空间点 P 在左右图像中的成像位置不同：相机越近（深度 Z 越小），同一物体在两图中的位置差异越大。校正后（两相机光轴平行、光心连线水平）这种差异只剩水平方向——同名点位于同一极线上，匹配从二维搜索降为一维。",
      "深度换算 Z = f·B/d 中 f 是像素单位的焦距、B 是米单位的基线。三个量的权衡构成双目系统的设计约束：基线越大远距精度越高但近处遮挡越严重；焦距越长视差越敏感但视场越窄。误差传播公式 ΔZ ≈ Z²/(f·B)·Δd 说明深度误差随深度平方增长——视差测量的 1 像素误差在 2 米处可能只有几厘米误差，在 20 米处可能放大到数米。",
      "由此得出双目的能力边界：适合中近距离（数米内）高精度测距；远距离需要更大的基线或更高分辨率（增大 f 的等效做法）。激光雷达与 ToF 没有这个平方衰减问题，这也是自动驾驶「多传感器融合」的物理动机。",
    ],
    formulas: [
      {
        name: "视差定义",
        expression: "d = x_left − x_right",
        latex: "d = x_{\\text{left}} - x_{\\text{right}}",
        note: "校正后同名点只存在水平位移。",
      },
      {
        name: "深度换算",
        expression: "Z = f · B / d",
        latex: "Z = \\frac{fB}{d}",
        note: "f 焦距（像素），B 基线（米），深度与视差成反比。",
      },
      {
        name: "深度误差",
        expression: "ΔZ ≈ Z² / (f·B) · Δd",
        latex: "\\Delta Z \\approx \\frac{Z^2}{fB}\\,\\Delta d",
        note: "深度越大，同样视差误差造成的深度误差越大。",
      },
    ],
    sources: [
      { label: "Hartley, Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., Cambridge 2004", note: "双目几何与三角化的权威推导" },
      { label: "Scharstein, Szeliski, A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms, IJCV 2002", note: "立体匹配方法的系统分类与评测" },
    ],
  },
  {
    id: "rectification-epipolar",
    title: "极线校正与对极几何",
    takeaway: "对极几何约束「同名点必在对方极线上」；校正把这约束变成「同一水平线」，把匹配简化成一维搜索。",
    pipeline: ["标定内外参", "求基础矩阵 F", "计算校正映射", "行对齐重映射", "一维匹配"],
    paragraphs: [
      "对极几何描述两个视角的内在约束：空间点 P、左光心 O_L、右光心 O_R 构成的平面（对极平面）与两幅成像平面的交线是对极线——P 在左图的投影，其右图对应点必在右图的对应极线上。这个约束由基础矩阵 F（3×3，7 自由度）编码，可从 8 对以上匹配点线性估计。F 把「全图搜索」降为「沿极线搜索」，是匹配前的最大剪枝。",
      "实际系统更希望极线水平：标定相机内外参后，用 Bouguet 算法对两幅图分别构造旋转矩阵（各转一半以保持畸变最小），使光轴严格平行、光心连线水平。校正后同名点行号相同（y_L = y_R），匹配只需在同一行水平搜索，且视差 d = x_L − x_R 直接进入深度公式。双目标定的质量决定校正质量，进而决定整条链路的精度上限。",
      "若没有标定（如网上视频），可以先从匹配点估计 F 再做无标定校正（Hartley 算法），但精度低于有标定流程。课程实验 epipolar_geometry 与 triangulation 交互案例演示了极线与三角化的几何关系。",
    ],
    sources: [
      { label: "Hartley, Zisserman, Multiple View Geometry, 2nd ed. 2004", note: "第 9~11 章：对极几何、基础矩阵与校正" },
      { label: "Fusiello et al., A compact algorithm for rectification of stereo pairs, Machine Vision and Applications 2000", note: "经典极线校正算法" },
    ],
  },
  {
    id: "stereo-matching",
    title: "立体匹配四步法与半全局匹配",
    takeaway: "立体匹配的标准管线是「代价计算 → 代价聚合 → 视差选择 → 后处理」，SGM 用多方向路径聚合把局部方法做到全局最优的水平。",
    pipeline: ["逐像素代价计算", "多方向代价聚合", "WTA 选择视差", "左右一致性检查", "亚像素插值"],
    paragraphs: [
      "代价计算衡量「左图像素与右图候选位置的相似度」：SAD/SSD（绝对/平方差）简单快速但怕曝光差异；Census 变换把邻域灰度关系编码成二进制串再算汉明距离，对光照鲁棒，是 SGM 的默认选择；互相关（ZNCC）去除均值方差的影响。逐像素代价一般构建成 W×H×D 的代价立方体，D 是视差搜索范围。",
      "代价聚合把邻域信息汇入每个像素的代价——单像素匹配在弱纹理区会失灵（一整块白墙哪儿都像），聚合让「周围都支持这个视差」的证据参与决策。SGM（Semi-Global Matching，2008）沿多个一维方向（8 或 16 条路径）做动态规划，路径惩罚项抑制视差跳变，最后把所有路径的代价逐像素相加——它叫「半全局」是因为每个方向内部是全局最优的动态规划，方向之间只是简单相加，计算量远低于真正的二维全局优化，质量接近。",
      "视差选择用 Winner-Take-All 取聚合代价最小的视差。后处理三板斧：左右一致性检查（左右图各自算视差，不一致的判为遮挡或误匹配）、亚像素插值（在最小代价附近抛物线拟合得到亚像素视差）、小连通域剔除。SGM 至今是工业双目（AGV、机器人）的主力算法，深度学习方法（PSMNet、RAFT-Stereo）在公开榜单上精度更高但计算开销大。",
    ],
    sources: [
      {
        label: "Hirschmüller, Stereo Processing by Semiglobal Matching and Mutual Information, IEEE TPAMI 2008",
        note: "SGM 原始论文",
      },
      { label: "Middlebury Stereo Evaluation", note: "立体匹配标准评测平台", link: "https://vision.middlebury.edu/stereo/" },
      { label: "Chang, Chen, PSMNet: Pyramid Stereo Matching Network, CVPR 2018", note: "深度学习立体匹配的代表", link: "https://arxiv.org/abs/1803.08669" },
    ],
  },
  {
    id: "depth-sensing",
    title: "四种深度获取方式的工程取舍",
    takeaway: "被动双目、结构光、ToF 与激光雷达分别站在「成本—精度—环境适应性」三角的不同顶点，没有全能方案。",
    pipeline: ["被动双目（视差）", "结构光（图案形变）", "ToF（飞行时间）", "激光雷达（激光测距）", "多传感器融合"],
    paragraphs: [
      "被动双目靠纹理与光照吃饭：弱纹理（白墙）、重复纹理（百叶窗）、光照剧变都会导致误匹配，但成本低、无主动光源、可远距离工作。结构光向场景投射已知图案（条纹、编码点阵），观察图案在物体表面的形变反算深度——iPhone Face ID 是典型实现，近距离精度可达亚毫米，但室外强光淹没图案、距离远了图案分辨率不足。",
      "ToF 直接测量光脉冲往返时间（或相位差），帧率高、实时性好，但存在多径干扰（光反射多次到达）与功耗问题，精度随距离下降。激光雷达逐点扫描激光测距，精度最高（厘米级）、距离最远（200 米+），输出稀疏点云；成本高、机械扫描的可靠性是痛点，固态激光雷达正在解决。",
      "工程实践中的选择逻辑：室内近距离交互选结构光或 ToF；中距离（1~10 米）低成本选被动双目；远距离高精度（自动驾驶）选激光雷达 + 摄像头融合。融合方案里，双目提供稠密纹理深度、激光雷达提供稀疏高置信深度、IMU 提供运动先验，三者互补正是多目视觉章的落地出口。",
    ],
    sources: [
      { label: "Szeliski, Computer Vision: Algorithms and Applications, 2nd ed. 2022", note: "深度传感器与立体视觉的系统讲解", link: "https://szeliski.org/Book/" },
      { label: "Izadi et al., KinectFusion: Real-time 3D Reconstruction and Interaction Using a Moving Depth Camera, UIST 2011", note: "消费级深度相机的标志性应用" },
    ],
  },
];
