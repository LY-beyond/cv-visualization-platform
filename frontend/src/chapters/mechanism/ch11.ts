import type { MechanismContent } from "./types";

/** 第 11 章 生成模型 */
export const ch11Mechanism: MechanismContent = [
  {
    id: "ae-vae",
    title: "自编码器与 VAE：先学「压缩」再谈生成",
    takeaway: "自编码器学习「图像 → 潜变量 → 图像」的往返映射；VAE 把潜变量约束成概率分布，让采样生成成为可能。",
    pipeline: ["编码器压缩", "潜变量 z", "解码器重建", "重建损失", "（VAE）KL 正则"],
    paragraphs: [
      "普通自编码器（AE）用编码器把图像压成低维向量 z、解码器从 z 重建原图，训练目标是重建误差。它的价值在于「压缩本身」：潜变量学到了图像的关键结构。但 AE 的潜空间没有约束——训练分布之外的 z 解码出的图像毫无意义，因此不能直接用于生成。",
      "VAE（Variational Autoencoder，2013）给潜空间加上概率结构：编码器不输出一个点，而输出分布的均值 μ 与方差 σ（重参数化 z = μ + σ·ε 采样），并用 KL 散度把 z 的分布拉向标准正态 N(0, I)。损失 = 重建项 + KL 正则。训练后，从 N(0, I) 采样的 z 都对应「合理的图像」，生成 = 解码器(采样)。",
      "VAE 的弱点是重建模糊：KL 正则迫使潜变量「平滑」，解码器对相邻 z 的输出渐变，缺乏生成锐利细节的能力。这条「模糊但稳定」的路线与 GAN「锐利但不稳定」形成对照，也是理解后续扩散模型的参照系。课程实验 vae_latent_lab 把二维潜空间网格与插值做成可交互视图：连续潜空间里拖动 t 能看到语义渐变，同样的操作在 AE 的离散潜点上会破碎。",
    ],
    formulas: [
      {
        name: "重参数化采样",
        expression: "z = μ + σ ⊙ ε，ε ~ N(0, I)",
        latex: "z = \\mu + \\sigma \\odot \\varepsilon,\\quad \\varepsilon \\sim \\mathcal{N}(0, I)",
        note: "把「采样」变成可导运算，梯度可以穿过随机层。",
      },
    ],
    sources: [
      {
        label: "Kingma, Welling, Auto-Encoding Variational Bayes, ICLR 2014",
        note: "VAE 的原始论文",
        link: "https://arxiv.org/abs/1312.6114",
      },
    ],
  },
  {
    id: "gan",
    title: "GAN：生成器与判别器的极小极大博弈",
    takeaway: "GAN 把生成问题变成两个网络的对抗：造假者与鉴定者共同进化，平衡点是「以假乱真」。",
    pipeline: ["采样潜变量 z", "生成器 G(z) 造假", "判别器 D 打分", "交替更新", "平衡：D 输出 ≈ 0.5"],
    paragraphs: [
      "GAN 的目标函数是极小极大博弈：判别器 D 最大化「分辨真假」的对数似然（真实样本判 1、生成样本判 0），生成器 G 最小化被识破的概率 E[log(1 − D(G(z)))]。理论平衡点在 D 无法区分真假（处处输出 0.5），此时 G 的分布等于数据分布。",
      "训练动力学比目标函数更重要：G 与 D 必须保持「棋逢对手」——D 太强时 G 的梯度消失（log(1−D) 饱和），太弱时 G 学不到有效信号。非饱和损失 L_G = −E[log D(G(z))] 是实践中的标准解法：训练初期 D 轻松分辨真假时，G 仍能获得有效梯度。优化轨迹因此像一个双人博弈的 saddle point 搜索，而非普通损失下降。",
      "GAN 的评价与训练同样微妙：IS（Inception Score）衡量「类别清晰 + 多样性」，FID（Fréchet Inception Distance）比较生成分布与真实分布在高维特征空间的距离（越低越好），FID 至今是图像生成的事实标准。GAN 系列的谱系（DCGAN → WGAN → StyleGAN → BigGAN）本质上是「让博弈稳定」的工程史。",
    ],
    formulas: [
      {
        name: "极小极大目标",
        expression: "min_G max_D E_x[log D(x)] + E_z[log(1 − D(G(z)))]",
        latex: "\\min_G\\max_D\\; \\mathbb{E}_x[\\log D(x)] + \\mathbb{E}_z[\\log(1-D(G(z)))]",
        note: "D 最大化判别力，G 最小化被识破概率。",
      },
      {
        name: "生成器损失（非饱和形式）",
        expression: "L_G = −E_z[log D(G(z))]",
        latex: "L_G = -\\mathbb{E}_z[\\log D(G(z))]",
        note: "训练初期梯度更稳，避免饱和。",
      },
    ],
    sources: [
      {
        label: "Goodfellow et al., Generative Adversarial Nets, NeurIPS 2014",
        note: "GAN 原始论文，含理论平衡点分析",
        link: "https://papers.nips.cc/paper_files/paper/2014/hash/5ca3e9b122f61f8f06494bf97f1f6aa5-Abstract.html",
      },
    ],
  },
  {
    id: "dcgan",
    title: "DCGAN：把 GAN 训练稳下来的工程配方",
    takeaway: "DCGAN 用一套卷积架构约定（转置卷积上采样、BN、LeakyReLU、无全连接）把 64×64 图像生成做到稳定可复现。",
    pipeline: ["z ~ N(0,1) 100 维", "投影 + 转置卷积逐层放大", "BatchNorm 稳定分布", "Tanh 输出图像", "卷积判别器"],
    paragraphs: [
      "DCGAN（2016）的贡献不是新理论而是一套稳定的架构约定：生成器用转置卷积逐层上采样（k=4、s=2、p=1 时尺寸翻倍），判别器用步长卷积下采样，全部去掉全连接层；两层之间加 BatchNorm（G 输出层与 D 输入层除外）；激活用 ReLU（G）与 LeakyReLU（D，斜率 0.2）；输出层 Tanh。这套配方让 64×64 人脸/卧室生成在单卡上稳定训练。",
      "DCGAN 论文还贡献了两个可视化方法：潜变量插值（两个 z 之间的线性插值解码出语义渐变，说明潜空间连续）与「取消勾选」实验（逐层可视化卷积特征）。固定噪声逐轮回放可以观察生成质量的提升过程——课程实验 gan_lab 正是这样做的。",
      "StyleGAN 系列把质量推到高分辨率：风格调制（把潜变量逐层注入控制不同粒度的特征）、渐进生长（先训低分辨率再逐级放大）、逐噪声注入（细节层面的随机性）。这些机制让 StyleGAN 成为研究潜空间语义编辑的标准工具，但也把训练难度推高——「质量与稳定性的权衡」在 GAN 家族内部始终存在。",
    ],
    formulas: [
      {
        name: "转置卷积输出尺寸",
        expression: "H_out = (H_in − 1)·s − 2p + k",
        latex: "H_{\\text{out}} = (H_{\\text{in}}-1)s - 2p + k",
        note: "k=4、s=2、p=1 时尺寸翻倍，DCGAN 的标准上采样配置。",
      },
    ],
    sources: [
      {
        label: "Radford, Metz, Chintala, Unsupervised Representation Learning with Deep Convolutional GANs, ICLR 2016",
        note: "DCGAN 架构约定的原始论文",
        link: "https://arxiv.org/abs/1511.06434",
      },
      {
        label: "Karras et al., A Style-Based Generator Architecture for Generative Adversarial Networks (StyleGAN), CVPR 2019",
        note: "风格调制生成器",
        link: "https://arxiv.org/abs/1812.04948",
      },
    ],
  },
  {
    id: "mode-collapse",
    title: "模式坍塌：GAN 训练的头号失败模式",
    takeaway: "当 G 发现「一种假样本能骗过 D」时，它会放弃多样性——表现就是生成网格里的图像高度雷同。",
    pipeline: ["G 找到易骗样本", "D 适应", "G 收缩到子集", "多样性丢失", "FID 恶化"],
    paragraphs: [
      "模式坍塌（mode collapse）是 GAN 最常见的训练失败：数据分布有多个模式（不同类别、不同姿态），G 可能只覆盖其中一个模式——比如 MNIST 上只会写数字 1。原因在于 G 的优化是「针对当前 D」的：一旦某个子分布能骗过 D，优化梯度就把 G 拉向这个局部最优，其他模式的样本再也不会被生成。",
      "诊断方法直接：固定 z 观察生成网格，若不同 z 产出相似图像即坍塌；FID 上升 + 多样性指标（如 batch 内特征方差）下降是定量信号。缓解手段从损失入手——WGAN 用 Wasserstein 距离替代 JS 散度，梯度更平滑且不会饱和；unrolled GAN 让 G 更新时考虑 D 的未来反应；从结构入手——minibatch discrimination 让 D 能看出「一批样本是否雷同」；从数据入手——更强的正则与梯度惩罚。",
      "课程实验把模式坍塌做成可控观察：gan_lab 的 DCGAN 在 MNIST 上训练，固定噪声逐轮回放 + loss 曲线 + 生成网格，调低学习率、调整 G/D 更新比例等参数可以看到坍塌的发生与恢复。理解坍塌的机制，比记住「调参技巧」更能建立对对抗训练的直觉。",
    ],
    sources: [
      { label: "Salimans et al., Improved Techniques for Training GANs, NeurIPS 2016", note: "minibatch discrimination 等缓解手段", link: "https://arxiv.org/abs/1606.03498" },
      { label: "Arjovsky, Chintala, Bottou, Wasserstein Generative Adversarial Networks, ICML 2017", note: "WGAN 损失改进", link: "https://arxiv.org/abs/1701.07875" },
    ],
  },
  {
    id: "diffusion",
    title: "扩散模型：从噪声到图像的迭代去噪",
    takeaway: "扩散模型把生成拆成上千个「去一点噪声」的小步，训练稳定、质量最高，代价是采样慢。",
    pipeline: ["前向：逐步加噪", "反向：预测噪声", "从纯噪声出发", "迭代去噪", "生成图像"],
    paragraphs: [
      "DDPM（2020）定义两套过程：前向过程按固定调度给图像逐步加高斯噪声（T 步后变成纯噪声），反向过程训练一个网络预测「每一步加入的噪声」，推理时从纯噪声出发反复减去预测的噪声得到图像。训练目标异常简单——均方误差 ε‖ε − ε_θ(x_t, t)‖²，且每步只加一点噪声使问题容易学，这带来了 GAN 缺失的训练稳定性。",
      "扩散模型的样本质量全面超越 GAN，但采样要跑完上千步网络前向——慢是唯一的短板。加速路线有三：改进调度（DDIM 用少于训练步数的采样序列）、蒸馏（渐进蒸馏把上千步压到 4~8 步）、潜空间扩散。",
      "潜空间扩散（Stable Diffusion / LDM，2022）是工程转折点：先用 VAE 把图像压到 1/8 分辨率的潜空间，扩散过程全部发生在潜空间，解码器负责还原——计算量下降约 64 倍，且可以加文本条件（CLIP 文本编码经交叉注意力注入）实现文生图。文生图、图生图、ControlNet 等应用都建立在这套「潜空间 + 条件注入」的框架上。平台 diffusion_lab 演示了逐步去噪的采样过程。",
    ],
    formulas: [
      {
        name: "DDPM 噪声预测目标",
        expression: "L = E_{t, x₀, ε} ‖ε − ε_θ(x_t, t)‖²",
        latex: "L = \\mathbb{E}_{t,x_0,\\varepsilon}\\left\\lVert \\varepsilon - \\varepsilon_\\theta(x_t, t) \\right\\rVert^2",
        note: "网络预测当前步加入的噪声；x_t 由前向过程从 x₀ 加噪得到。",
      },
    ],
    sources: [
      {
        label: "Ho, Jain, Abbeel, Denoising Diffusion Probabilistic Models, NeurIPS 2020",
        note: "DDPM 原始论文",
        link: "https://arxiv.org/abs/2006.11239",
      },
      {
        label: "Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, CVPR 2022",
        note: "潜空间扩散（Stable Diffusion 的基础）",
        link: "https://arxiv.org/abs/2112.10752",
      },
    ],
  },
];
