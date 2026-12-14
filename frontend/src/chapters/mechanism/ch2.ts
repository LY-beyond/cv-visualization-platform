import type { MechanismContent } from "./types";

/** 第 2 章 基础知识：数字图像、传统特征与频域 */
export const ch2Mechanism: MechanismContent = [
  {
    id: "image-representation",
    title: "数字图像与成像：从光子到像素阵列",
    takeaway: "图像是三维场景的二维离散采样，颜色空间与成像模型决定了后续所有算法能看到什么。",
    pipeline: ["光信号", "传感器采样", "颜色空间表示", "数字矩阵", "预处理"],
    paragraphs: [
      "数字图像的本质是对连续光场做空间采样与量化：传感器（CCD/CMOS）把每个像素位置的入射光强转换为整数。灰度图每像素一个数值，RGB 每像素三个通道，HSV 则把颜色拆成色相、饱和度与明度，让「颜色判断」这类任务可以只在色相通道上进行。深度图不是光照而是距离的采样，RGB-D 与点云把二维图像扩展到三维表示。",
      "灰度转换公式 Gray = 0.299R + 0.587G + 0.114B 并非任意取值，而是按人眼视锥细胞对不同波长敏感度加权的结果——绿色通道贡献了约六成的亮度感知，这就是为什么把绿色通道抽出来单独处理往往等价于灰度图。课件中采用 0.3/0.59/0.11 的近似权重，工程上两者可以互换。",
      "透镜成像模型回答「多远的物体能清晰成像」：焦距 f、物距 Z 与像距 z 满足 1/f = 1/Z + 1/z。当传感器平面放在像距处时，位于物距 Z 的平面清晰成像，其余深度产生弥散圆——这就是景深的几何解释，也是第 8 章双目视觉「用两个视角恢复深度」的物理出发点。",
    ],
    formulas: [
      {
        name: "灰度转换",
        expression: "Gray = 0.299·R + 0.587·G + 0.114·B",
        latex: "\\text{Gray} = 0.299R + 0.587G + 0.114B",
        note: "ITU-R BT.601 标准权重，按人眼对绿光最敏感分配。",
      },
      {
        name: "透镜成像",
        expression: "1/f = 1/Z + 1/z",
        latex: "\\frac{1}{f} = \\frac{1}{Z} + \\frac{1}{z}",
        note: "f 焦距、Z 物距、z 像距；决定清晰成像平面位置。",
      },
    ],
    figures: [
      {
        src: "/assets/course/ch2/ch2-depth.jpg",
        caption: "深度相机的分类：被动双目、结构光与 ToF",
        explanation:
          "课件图对比了三种获取深度的方式：被动双目靠两个视角的视差反算深度，成本低但依赖纹理；结构光向场景投射已知图案、利用图案形变解算深度，近距精度高但怕强光；ToF 直接测量光脉冲往返时间，帧率高但有多径干扰。这张图是第 8 章多目视觉的前置知识。",
      },
    ],
    sources: [
      { label: "Szeliski, Computer Vision: Algorithms and Applications, 2nd ed. 2022", note: "第 2~3 章对成像模型与颜色空间的系统讲解", link: "https://szeliski.org/Book/" },
    ],
  },
  {
    id: "lbp",
    title: "LBP：用邻域明暗关系编码纹理",
    takeaway: "LBP 把每个像素的 8 邻域比较结果压成一个 8 位编码，是最轻量的纹理描述子。",
    pipeline: ["取 3×3 邻域", "与中心像素比较", "生成二进制编码", "加权求和", "统计直方图"],
    paragraphs: [
      "LBP（Local Binary Pattern）的基本操作非常简单：对每个像素，把它的 8 个邻域像素逐一与中心像素比较，大于等于中心记 1，否则记 0，得到一个 8 位二进制数（0~255）。整幅图做完后统计直方图，直方图就是这块区域的纹理描述。它的核心思想是「只用相对明暗、不用绝对亮度」，因此对线性光照变化天然鲁棒——整体增亮或压暗不改变比较结果。",
      "基础 LBP 的不足是固定 3×3 窗口只能捕捉最细尺度的纹理，且编码对旋转敏感。后续改进包括：圆形 (P,R) 邻域支持任意半径与采样点数；uniform 模式（二进制跳变不超过 2 次）把 256 维压缩到 58 个均匀模式 + 1 个杂项桶，显著降低直方图维度并提升泛化；旋转不变版本对编码做循环移位取最小值。人脸识别中的经典做法是把图像分块、逐块统计 LBP 直方图再拼接，兼顾全局布局与局部纹理。",
      "LBP 至今仍活跃在嵌入式与工业场景：计算只需一次邻域比较，无需浮点运算，非常适合低功耗设备。它与第 6 章人脸识别中的 LBP 流程、第 3 章 BoW 流水线中的局部特征都能直接衔接。",
    ],
    formulas: [
      {
        name: "LBP 编码",
        expression: "LBP = Σ(p=0→7) s(g_p − g_c)·2^p，s(x)=1(x≥0) 否则 0",
        latex: "\\text{LBP} = \\sum_{p=0}^{7} s(g_p - g_c)\\cdot 2^p",
        note: "g_p 为邻域像素灰度，g_c 为中心像素灰度，得到 8 位二进制编码。",
      },
    ],
    sources: [
      { label: "Ojala, Pietikäinen, Harwood, A comparative study of texture measures, Pattern Recognition 1996", note: "LBP 的系统性比较研究" },
      {
        label: "Ojala, Pietikäinen, Mäenpää, Rotation invariant texture classification using LBP, IEEE TPAMI 2002",
        note: "圆形邻域、uniform 模式与旋转不变 LBP 的正式定义",
      },
    ],
  },
  {
    id: "sift",
    title: "SIFT：四阶段流水线构建尺度不变特征",
    takeaway: "SIFT 用「尺度空间找极值 → 精定位 → 定方向 → 生成描述符」四步，把局部小块变成对尺度、旋转、光照都不敏感的 128 维向量。",
    pipeline: ["尺度空间极值检测", "关键点精定位", "主方向分配", "生成 128 维描述符", "关键点匹配"],
    paragraphs: [
      "第一步构建尺度空间：用不同标准差的高斯核依次平滑原图，形成一组由粗到细的尺度层；再把相邻层相减得到 DoG（高斯差分）金字塔，用它近似高斯拉普拉斯算子。在每个尺度层的 3×3×3 邻域（空间 8 邻域 + 上下尺度各 9 个点）中寻找局部极值，同时检测到空间与尺度两个维度的稳定点。选择 DoG 而不是直接算高斯差分的原因是计算便宜——高斯金字塔本来就要逐层平滑，相减几乎不增加成本。",
      "第二步精定位：极值点是离散采样位置，直接用会有半像素级误差。SIFT 对候选点拟合二次泰勒展开，取极值偏移修正位置；同时用海森矩阵的主曲率比剔除边缘上的不稳定点，用对比度阈值剔除低响应点。经过这两道过滤，剩下的关键点在后续的尺度和旋转变化下才足够稳定。",
      "第三步定方向：以关键点为中心统计邻域梯度的方向直方图（36 桶），主峰值对应的方向作为主方向，超过主峰值 80% 的次峰值额外生成一个关键点。后续所有计算都相对主方向进行，这一步赋予 SIFT 旋转不变性。第四步生成描述符：把邻域旋转到主方向后划分为 4×4 个子区域，每个子区域统计 8 方向梯度直方图，拼接为 4×4×8 = 128 维向量，再做归一化与截断以抑制光照线性变化。",
      "匹配阶段用最近邻与次近邻的距离比（Lowe 建议 < 0.8）筛选可靠匹配，能剔除大量歧义匹配。SIFT 是手工特征时代的巅峰——它把「不变性」拆解成四个显式阶段逐一解决，这一分解思路本身至今仍是设计特征的参考模板。",
    ],
    figures: [
      {
        src: "/assets/course/ch2/ch2-gradient.jpg",
        caption: "HOG 中的梯度方向与幅值统计（与 SIFT 描述符同源的梯度统计思想）",
        explanation:
          "这张课件图展示了梯度方向直方图的统计方式：每个像素的梯度由幅值与方向组成，方向按角度分桶累加幅值。SIFT 的描述符（4×4 子区域 × 8 方向）与 HOG 的 cell 直方图都建立在这同一套梯度统计之上——理解这张图就同时理解了两个特征的构造单元。",
      },
    ],
    formulas: [
      {
        name: "尺度空间",
        expression: "L(x, y, σ) = G(x, y, σ) ∗ I(x, y)",
        latex: "L(x,y,\\sigma) = G(x,y,\\sigma) * I(x,y)",
        note: "G 为高斯核，σ 控制平滑尺度；相邻 σ 层相减得到 DoG。",
      },
      {
        name: "DoG 近似",
        expression: "D(x, y, σ) = L(x, y, kσ) − L(x, y, σ)",
        latex: "D(x,y,\\sigma) = L(x,y,k\\sigma) - L(x,y,\\sigma)",
        note: "DoG 是归一化高斯拉普拉斯的近似，后者对尺度具有良好的极值稳定性。",
      },
    ],
    sources: [
      {
        label: "Lowe, Object Recognition from Local Scale-Invariant Features, ICCV 1999",
        note: "SIFT 的会议版本，首次提出四阶段框架",
      },
      {
        label: "Lowe, Distinctive Image Features from Scale-Invariant Keypoints, IJCV 2004",
        note: "SIFT 的期刊完整版，含 128 维描述符与匹配策略",
        link: "https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf",
      },
      {
        label: "Mikolajczyk, Schmid, A performance evaluation of local descriptors, IEEE TPAMI 2005",
        note: "SIFT 在各类描述子对比基准中的表现",
      },
    ],
  },
  {
    id: "hog",
    title: "HOG：梯度方向直方图与块归一化",
    takeaway: "HOG 把局部外观编码为「cell 内梯度方向分布 + block 间对比度归一化」，配合线性 SVM 成为行人检测的经典方案。",
    pipeline: ["Gamma 归一化", "计算梯度", "cell 方向直方图", "block 归一化", "线性 SVM 分类"],
    paragraphs: [
      "HOG（Histograms of Oriented Gradients）的设计动机来自一个观察：物体的形状可以由局部梯度方向的分布很好地描述，而精确的梯度位置反而不重要——边缘出现在哪个像素并不关键，关键在于「这一小块区域里竖直边缘占多少、水平边缘占多少」。这与 SIFT 描述符同源，但 HOG 立足于整幅图的密集统计而非稀疏关键点。",
      "流程上，HOG 先做可选的 gamma 压缩降低光照影响，然后用一阶差分算子（论文中 [-1, 0, 1] 模板效果最好）计算每个像素的梯度幅值与方向；把图像划分为 8×8 像素的 cell，每个 cell 内按 9 个方向桶统计梯度幅值；再把相邻 2×2 个 cell 组成 block，对 block 内的 36 维向量做 L2 归一化后以 8 像素步长滑动。归一化是关键一步——同一个 cell 会出现在多个 block 中，重复归一化让局部对比度变化被平均掉，显著提升光照鲁棒性。",
      "论文最重要的实验结论是：HOG + 线性 SVM 在 MIT 行人库上达到 100% 检出率，且「平滑梯度 + 强局部归一化」比任何非线性变种都更有效。HOG 的 block 归一化思想影响了后续无数特征设计，也提示了一个普遍规律——手工特征的性能上限往往由归一化策略而非特征本身决定。",
    ],
    figures: [
      {
        src: "/assets/course/ch2/ch2-gradient.jpg",
        caption: "HOG 的梯度方向与幅值统计示意",
        explanation:
          "图中每个箭头表示该位置的梯度方向（箭头指向）与幅值（长度），cell 内的箭头群被统计成方向直方图。行人轮廓处的方向分布高度规律（肩部水平、躯干竖直），这正是 HOG + 线性 SVM 能识别行人的原因。",
      },
    ],
    formulas: [
      {
        name: "梯度幅值与方向",
        expression: "|∇I| = √(Gx² + Gy²)，θ = arctan(Gy / Gx)",
        latex: "|\\nabla I| = \\sqrt{G_x^2 + G_y^2},\\quad \\theta = \\arctan(G_y/G_x)",
        note: "Gx、Gy 为水平与垂直一阶差分；方向按无符号 0°~180° 分 9 桶。",
      },
    ],
    sources: [
      {
        label: "Dalal, Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005",
        note: "HOG 原始论文，含大量消融实验",
      },
      {
        label: "Dalal, Triggs, Schmid, Feature Pyramid, HOG and SVM, ICPR 2006",
        note: "把 HOG 扩展到多尺度金字塔检测",
      },
    ],
  },
  {
    id: "hough",
    title: "Hough 变换：把检测变成参数空间投票",
    takeaway: "Hough 变换把「图像空间找直线」改写成「参数空间找峰值」，用投票机制把离散的边缘点聚合成几何结构。",
    pipeline: ["边缘检测", "参数空间量化", "逐点投票", "累加器取峰值", "反解几何参数"],
    paragraphs: [
      "直线的经典 Hough 变换用极坐标参数化：图像中每条直线由 (ρ, θ) 唯一确定，ρ 是原点到直线的垂线距离，θ 是垂线的方向角。每个边缘点 (x, y) 满足 ρ = x·cosθ + y·sinθ——把固定点代入，就得到参数空间中的一条正弦曲线。让每个边缘点为其穿过的所有 (ρ, θ) 格子投票，共线边缘点的曲线会相交于同一格，累加器峰值就对应图像中最显著的直线。",
      "这种「证据聚合」的思想可以推广到任意可参数化的形状：检测圆时参数为 (cx, cy, r)，累加器升为三维（或利用圆上点梯度方向把投票限制在半径方向，降回二维）；广义 Hough 变换更进一步，用 R-Table 编码任意形状的参考点偏移投票。参数空间离散化的精度直接决定定位精度与计算量，需要按任务权衡。",
      "Hough 变换的价值在于对断裂与噪声的鲁棒性：不要求边缘完整连通，只要证据足够多就能投票出结果，这使它成为车道线检测、圆检测（表盘、瓶口）等工业任务中的常青方法。代价是参数空间维度随形状复杂度增长，三维以上的投票在工程上就比较昂贵了。",
    ],
    formulas: [
      {
        name: "直线的极坐标参数化",
        expression: "ρ = x·cosθ + y·sinθ",
        latex: "\\rho = x\\cos\\theta + y\\sin\\theta",
        note: "每个边缘点在 (ρ, θ) 参数空间中对应一条正弦曲线。",
      },
    ],
    sources: [
      { label: "Hough, Patent US3069654, 1962", note: "Hough 变换的原始专利" },
      {
        label: "Duda, Hart, Use of the Hough transformation to detect lines and curves in pictures, CACM 1972",
        note: "提出极坐标参数化，使 Hough 变换成为实用算法",
      },
    ],
  },
  {
    id: "frequency-domain",
    title: "频域分析：DFT、DCT、DWT 与感知哈希",
    takeaway: "把图像从空间域搬到频率域，就能把「整体轮廓」与「细节纹理」分开处理——这是压缩、复原与哈希的共同基础。",
    pipeline: ["空间域图像", "正交变换", "频域系数", "系数处理", "逆变换重建"],
    paragraphs: [
      "二维 DFT 把图像分解成不同频率的正弦平面波的叠加：低频系数对应整体亮度与缓变区域，高频系数对应边缘与纹理。直接显示幅度谱要取 log(1+|F|) 压缩动态范围，否则低频会淹没高频；但比较两幅图的频带能量占比时必须回到原始功率 r² + i²——对数运算会改变占比，这是课件特别强调的易错点。快速傅里叶变换（FFT）把 O(N²) 的直接计算降到 O(N log N)，使频域处理具备工程可行性。",
      "DCT（离散余弦变换）可以看作「只用余弦基的 DFT」，它在自然图像上的关键是能量集中性：大部分能量集中在左上角低频系数，右下角高频系数幅值很小。JPEG 压缩正是利用这一点——量化后丢弃大部分高频系数，只保留少量低频即可近似重建。DWT（离散小波变换）则用 Haar 等小波基做多分辨率分解：单层分解得到 LL（低频近似）与 LH/HL/HH（水平、垂直、对角细节）四个子带，子带尺寸是原图一半且可精确重建，兼顾压缩与分析。",
      "感知哈希 pHash 把 DCT 用在了另一个方向：缩放图像到 32×32，做 DCT 后只取左上 8×8 低频块、排除直流分量，用其余 63 个系数的中值做二值化得到 64 bit 指纹。两幅图是否近似相同，只需比较指纹的汉明距离——距离小于阈值即判定重复。它对缩放、压缩、轻微调色都鲁棒，是以图搜图与视频去重的实用方案。频域思想的一条暗线贯穿始终：低频承载「内容」，高频承载「细节」，不同任务选择保留或丢弃不同的频带。",
    ],
    formulas: [
      {
        name: "二维 DFT",
        expression: "F(u,v) = Σx Σy f(x,y)·e^(−j2π(ux/M + vy/N))",
        latex: "F(u,v) = \\sum_{x=0}^{M-1}\\sum_{y=0}^{N-1} f(x,y)\\,e^{-j2\\pi(ux/M+vy/N)}",
        note: "幅度谱 |F| 表示各频率分量强度。",
      },
      {
        name: "二维 DCT-II",
        expression: "C(u,v) = α(u)α(v) Σx Σy f(x,y) cos(π(2x+1)u/2M) cos(π(2y+1)v/2N)",
        latex: "C(u,v) = \\alpha(u)\\alpha(v)\\sum_x\\sum_y f(x,y)\\cos\\frac{\\pi(2x+1)u}{2M}\\cos\\frac{\\pi(2y+1)v}{2N}",
        note: "自然图像下能量集中于低频，是 JPEG 与 pHash 的基础。",
      },
    ],
    sources: [
      { label: "Ahmed, Natarajan, Rao, Discrete Cosine Transform, IEEE Trans. Computers 1974", note: "DCT 的原始论文" },
      { label: "Wallace, The JPEG still picture compression standard, IEEE Trans. CE 1992", note: "JPEG 如何利用 DCT 能量集中性的权威说明" },
    ],
  },
  {
    id: "conv-pool",
    title: "卷积与池化：从固定算子到可学习滤波器",
    takeaway: "卷积核滑动加权求和提取局部模式；当核的权重从人工设定改为数据学习，就迈进了深度学习的大门。",
    pipeline: ["输入图像", "卷积核滑动", "逐位置加权求和", "激活函数", "池化下采样"],
    paragraphs: [
      "二维卷积的数学形式很简单：核 w 在输入 x 上按步长滑动，每个位置做加权求和加偏置。步长 S 与填充 P 决定输出尺寸 O = ⌊(W − K + 2P)/S⌋ + 1——卷积语义（核翻转）与互相关（不翻转）在深度学习中通用互相关实现，因为权重是学出来的，翻转与否不影响表达能力。RGB 三通道输入时，每个核实际上是 K×K×3 的三维权重，三个通道分别卷积后相加，得到单通道响应。",
      "卷积的三个先验——局部连接（只看 K×K 邻域）、权值共享（同一核扫全图）、平移等变（输入平移则特征图平移）——让参数量从全连接的天文数字降到 K²·C_in·C_out，同时编码了「视觉模式与位置无关」的归纳偏置。固定权重的卷积是 Sobel、高斯这类传统滤波器；把权重交给反向传播学习，同一个算子就变成了特征提取器，这正是第 3 章 CNN 的入口。",
      "池化对特征图做下采样：最大池化取窗口内最大响应，保留最显著的激活；平均池化取均值，保留整体强度。它带来两样东西：分辨率减半使后续计算量下降，以及小范围平移不变性——窗口内的目标平移几个像素，池化输出基本不变。现代网络中池化逐渐被步长为 2 的卷积替代，但「逐级降低分辨率、逐级抽象语义」的金字塔结构仍是所有视觉骨干网络的骨架。",
    ],
    formulas: [
      {
        name: "二维卷积",
        expression: "y[i,j] = Σ_u Σ_v w[u,v]·x[i+u, j+v] + b",
        latex: "y[i,j] = \\sum_u \\sum_v w[u,v]\\,x[i+u,j+v] + b",
        note: "核 w 滑动加权求和；输出尺寸 O = ⌊(W − K + 2P)/S⌋ + 1。",
      },
    ],
    figures: [
      {
        src: "/assets/course/ch2/ch2-conv.jpg",
        caption: "RGB 三通道卷积计算过程：三个通道分别卷积后求和",
        explanation:
          "课件图演示了一个 K×K×3 的核在 RGB 图上的完整计算：每个通道与核的对应切片做二维卷积，得到的三张响应图逐元素相加并加偏置，输出一张特征图。N 个不同的核就得到 N 张特征图——这就是卷积层「通道数由核个数决定」的原因。",
      },
    ],
    sources: [
      {
        label: "LeCun et al., Gradient-Based Learning Applied to Document Recognition, Proc. IEEE 1998",
        note: "把卷积 + 池化组合成可学习网络的奠基论文（LeNet-5）",
        link: "https://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf",
      },
    ],
  },
  {
    id: "restoration-frontier",
    title: "从传统滤波到学习型复原：SwinIR、HAT 与 MambaIRv2",
    takeaway: "图像复原任务（去噪、超分、去压缩伪影）正沿着 CNN → Transformer → 状态空间模型的路线演进。",
    pipeline: ["传统固定算子", "CNN 复原", "窗口注意力复原", "混合注意力", "线性复杂度全局建模"],
    paragraphs: [
      "传统复原流程用固定算子完成去噪与增强：均值/高斯滤波平滑噪声、Sobel 等算子提取边缘、直方图均衡拉伸对比度。这些方法参数靠人工设定、结果可用 PSNR/SSIM 量化，但本质上是「一套参数处理所有图像」，换场景后泛化有限。",
      "SwinIR 把 Swin Transformer 的窗口自注意力引入复原：浅层卷积提取特征，多个残差 Swin 块用窗口注意力建模长程依赖（移位窗口让跨窗口信息交互成为可能），最后上采样重建。同一套结构覆盖超分、去噪与压缩伪影修复，只用任务相关的重建头。它证明了复原任务中「全局上下文」的价值——一块噪声区域的正确修复往往取决于远处的结构信息。",
      "HAT 在此之上引入混合通道注意力与重叠交叉注意力（OCAB），把更多输入像素纳入注意力计算，让重建更充分地利用远端证据；MambaIRv2 则代表第三条路线：用注意力态空间方程把全局建模的复杂度降到线性 O(N)，配合语义邻域引导解决状态空间模型的因果性限制。三条路线的对比可以浓缩为一个表：卷积是局部计算、注意力是 O(N²) 全局计算、状态空间是 O(N) 全局计算——它们分别对应第 3 章的三类骨干网络。",
    ],
    sources: [
      {
        label: "Liang et al., SwinIR: Image Restoration Using Swin Transformer, ICCVW 2021",
        note: "窗口注意力复原的代表",
        link: "https://arxiv.org/abs/2108.10257",
      },
      {
        label: "Chen et al., HAT: Activating More Pixels in Image Super-Resolution Transformer, CVPR 2023",
        note: "混合注意力进一步提升超分",
        link: "https://arxiv.org/abs/2205.04437",
      },
      {
        label: "Guo et al., MambaIRv2: Attentive State Space Restoration, arXiv 2024",
        note: "状态空间模型做线性复杂度复原",
        link: "https://arxiv.org/abs/2411.15269",
      },
    ],
  },
];
