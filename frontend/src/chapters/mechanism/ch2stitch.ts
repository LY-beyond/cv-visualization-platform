import type { MechanismContent } from "./types";

/** 第 2 章+ 特征点匹配与图像拼接 */
export const ch2StitchMechanism: MechanismContent = [
  {
    id: "transforms",
    title: "图像变换：从欧氏变换到单应矩阵",
    takeaway: "配准的核心是找到把「图 B 中的点」映射到「图 A 中对应点」的变换矩阵，变换等级由场景几何决定。",
    pipeline: ["确定变换类型", "构建矩阵形式", "代入匹配点对", "求解矩阵", "重投影验证"],
    paragraphs: [
      "二维变换是一个由弱到强的家族：欧氏变换（旋转 + 平移，3 自由度）保持长度与角度；相似变换再加均匀缩放（4 自由度）保持形状；仿射变换（6 自由度）允许非均匀缩放与错切，保持平行线；射影/单应变换（8 自由度）连平行性也不保证，但仍是平面到平面的投影，保持「点在线上」的关联结构。选择哪一级变换，取决于相机运动与场景几何：平面场景或纯旋转运动用单应，近似正视的扫描件用仿射即可。",
      "仿射与单应都用齐次坐标表示为 3×3 矩阵。仿射矩阵含 6 个未知数，每对匹配点提供 2 个方程，3 对不共线点可解；单应矩阵含 8 个自由度（第 9 个元素固定为 1 做尺度归一），需要 4 对不共线点，用 DLT（直接线性变换）把方程重写为 Ah = 0 的齐次线性系统再用 SVD 求解。实际求解时通常用 RANSAC 从数十对匹配中选 4 对估计，再对所有内点做最小二乘精化。",
      "变换矩阵的质量决定拼接质量：矩阵估计完成后要检查重投影误差（把图 B 特征点映射到图 A，与真实对应点的距离），误差过大说明存在错匹配或变换等级选错。第 7 章跟踪中的运动模型、第 8 章多目视觉的对极几何，用的都是同一套齐次坐标与矩阵估计工具。",
    ],
    formulas: [
      {
        name: "仿射变换",
        expression: "[x'; y'; 1] = [[a, b, tx], [c, d, ty], [0, 0, 1]] · [x; y; 1]",
        latex: "\\begin{bmatrix} x' \\\\ y' \\\\ 1 \\end{bmatrix} = \\begin{bmatrix} a & b & t_x \\\\ c & d & t_y \\\\ 0 & 0 & 1 \\end{bmatrix} \\begin{bmatrix} x \\\\ y \\\\ 1 \\end{bmatrix}",
        note: "6 自由度，保持平行线与长度比例，最少 3 对点求解。",
      },
      {
        name: "单应变换",
        expression: "p' ≈ H·p，H 为 3×3 齐次矩阵（8 自由度）",
        latex: "\\tilde{\\mathbf{p}}' \\approx H\\tilde{\\mathbf{p}}",
        note: "用于透视畸变场景，最少 4 对不共线点，用 DLT + SVD 求解。",
      },
    ],
    figures: [
      {
        src: "/assets/course/ch2-stitch/stitch-transform.jpg",
        caption: "图像变换与齐次坐标表示",
        explanation:
          "课件图从左到右演示了平移、旋转、缩放、仿射到射影的变换效果，右侧给出对应的矩阵形式。注意观察平行线的命运：前四级变换平行线始终平行，最右的射影变换让平行线相交于灭点——这正是透视几何的特征。",
      },
    ],
    sources: [
      { label: "Hartley, Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., Cambridge 2004", note: "变换矩阵、DLT 与几何估计的权威教材" },
    ],
  },
  {
    id: "ransac",
    title: "RANSAC：用随机采样对抗误匹配",
    takeaway: "RANSAC 的哲学是「不消除噪声，而是反复假设、寻找支持者最多的模型」。",
    pipeline: ["随机采样最小点集", "估计候选模型", "统计内点数量", "保留最佳模型", "内点精化参数"],
    paragraphs: [
      "特征匹配的输出中总混着误匹配：重复纹理导致的歧义、视野边缘的错配。最小二乘对离群点极其敏感——一对错匹配就能把单应矩阵拖偏。RANSAC（RANdom SAmple Consensus）换了一条思路：既然不知道哪些点是干净的，就随机抽最小点集（估计单需 4 对）猜一个模型，然后用这个模型检查全部点对——重投影误差小于阈值 ε 的计为内点。重复 N 轮后，内点最多的模型胜出，最后用全部内点做最小二乘精化。",
      "两个超参数决定 RANSAC 的行为。内点阈值 ε 太小则真匹配也可能被排除（内点不足、模型拟合差），太大则误匹配混入内点集合（模型被污染）；迭代次数 N 与内点率 w 相关，理论上 N = log(1−p) / log(1−w⁴)（p 为置信度、w 为内点率、4 为单应所需最小点对数）。内点率 50% 时约需 48 轮达到 99% 置信度；内点率降到 30% 时需要几百轮——这就是为什么先做相互最近邻 + 距离比预筛、把内点率提上去，RANSAC 才又快又稳。",
      "RANSAC 的影响远超拼接：从基础矩阵估计、点云配准到目标检测中的伪标签过滤，凡是「含噪声数据 + 参数模型」的估计问题都能看到它。课件实验里的 ransac_filter 案例可以直观调节阈值与迭代次数，观察内点率与模型质量的变化。",
    ],
    formulas: [
      {
        name: "内点判定",
        expression: "||H·p_i − p'_i|| ≤ ε 时判为内点",
        latex: "\\lVert H p_i - p'_i \\rVert \\le \\varepsilon",
        note: "ε 为重投影误差阈值；内点数最多的模型作为最终估计。",
      },
      {
        name: "迭代次数",
        expression: "N = log(1−p) / log(1−w⁴)",
        latex: "N = \\frac{\\log(1-p)}{\\log(1-w^4)}",
        note: "p 为期望置信度，w 为内点率，单应估计每次采样 4 对点。",
      },
    ],
    figures: [
      {
        src: "/assets/course/ch2-stitch/stitch-ransac.jpg",
        caption: "RANSAC 剔除误匹配：随机采样并统计内点",
        explanation:
          "左图显示原始匹配——大部分连线方向一致（正确匹配），少数连线交错扭曲（误匹配）。右图是 RANSAC 运行后的效果：只保留了支持同一单应模型的内点连线。注意正确模型的内点数远多于任何错误假设，这正是投票机制能胜出的原因。",
      },
    ],
    sources: [
      {
        label: "Fischler, Bolles, Random Sample Consensus, Communications of the ACM 1981",
        note: "RANSAC 原始论文",
        link: "https://doi.org/10.1145/358669.358692",
      },
      { label: "Hartley, Zisserman, Multiple View Geometry, 2nd ed. 2004", note: "第 4 章对 RANSAC 与估计理论的形式化讨论" },
    ],
  },
  {
    id: "blending",
    title: "全景融合：从接缝消除到多频段混合",
    takeaway: "拼接的最后一步是让两幅图的重叠区「无缝」过渡，融合策略决定成品的观感上限。",
    pipeline: ["计算重叠区域", "选择融合权重", "加权平均或多频段混合", "曝光补偿", "接缝检查"],
    paragraphs: [
      "最简单的融合是线性羽化（feathering）：重叠区内按到接缝的距离对两幅图做凸组合，距图 A 近的像素多取 A，反之多取 B。它实现简单、能消除硬接缝，但在光照差异明显时会留下「亮度渐变带」。更精细的做法是先做全局曝光补偿（估计两图的增益差并校正），再在接缝附近羽化。",
      "多频段融合（Burt & Adelson 的拉普拉斯金字塔混合）是品质最高的经典方案：把两幅图各自分解成拉普拉斯金字塔，低频分量用大范围权重过渡、高频分量用窄范围权重过渡。这样亮度差异（低频）被缓慢过渡掩盖，边缘细节（高频）则保持锐利——「低频慢、高频快」的混合规则让接缝既不突兀也不模糊。全景拼接工具（OpenCV stitcher、Autostitch）默认都采用这一策略。",
      "完整的全景系统是本课所有基础模块的汇演：SIFT 提特征、距离比筛选匹配、RANSAC 估计单应、变换 warp、曝光补偿与多频段融合。Brown & Lowe 的论文把这条流水线固化成自动全景的标准流程，值得作为「传统视觉流水线」的收官案例精读。",
    ],
    figures: [
      {
        src: "/assets/course/ch2-stitch/stitch-blend.jpg",
        caption: "重叠区域融合，消除拼接接缝",
        explanation:
          "课件图对比了直接拼接（左，可见明显接缝与亮度跳变）与羽化/多频段融合（右，重叠区平滑过渡）。实际系统中融合权重通常配合最佳接缝线（seam finding）使用：先在重叠区找一条误差最小的路径，再沿接缝做两侧羽化。",
      },
    ],
    sources: [
      { label: "Burt, Adelson, A Multiresolution Spline With Application to Image Mosaics, ACM Trans. Graphics 1983", note: "多频段融合的原始论文" },
      {
        label: "Brown, Lowe, Automatic Panoramic Image Stitching using Invariant Features, IJCV 2007",
        note: "自动全景拼接的完整流水线",
      },
    ],
  },
];
