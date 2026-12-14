import type { MechanismContent } from "./types";

/** 第 9 章 视觉问答 */
export const ch9Mechanism: MechanismContent = [
  {
    id: "vqa-task",
    title: "VQA 的任务形式与评价",
    takeaway: "VQA = 视觉编码 + 语言编码 + 多模态融合 + 答案生成，答案类型决定输出头用分类还是解码器。",
    pipeline: ["图像输入 + 问题输入", "视觉/语言编码", "多模态融合", "答案分类或文本生成", "准确率评价"],
    paragraphs: [
      "视觉问答的输入是「图像 + 自然语言问题」，输出是答案。答案类型跨度很大：是否判断（“Are there any dogs?”）、物体识别（“What is the man holding?”）、计数（“How many cars?”）、属性（颜色、材质）、空间关系（“What is behind the bench?”）与场景推理（“Why is the woman sad?”）。前几类接近分类，最后几类需要常识与推理。",
      "标准基准 VQA v2 有约 20 万张图、百万级问答对；评价用准确率——对是否类问题按「10 选 9」共识标注（10 个人中至少 9 个给同样答案才算真值），避免歧义问题虚高分数；WUPS 指标按词义相似度软性计分。VQA v2 特意让每个问题配两张「问题答案不同」的图，防止模型不看图、只靠问题先验猜答案。",
      "这个「先验 vs 看图」的教训值得记住：早期模型用「问 Yes/No 答比例」这类语言先验就能拿到 60%+ 准确率。评价体系与数据设计的进步，与模型架构的进步同等重要。",
    ],
    sources: [
      {
        label: "Antol et al., VQA: Visual Question Answering, ICCV 2015",
        note: "VQA 任务定义、基准与评价指标的原始论文",
        link: "https://arxiv.org/abs/1505.00468",
      },
      {
        label: "Goyal et al., Making the V in VQA Matter (VQA v2), CVPR 2017",
        note: "平衡配对设计抑制语言先验",
        link: "https://arxiv.org/abs/1612.00837",
      },
    ],
  },
  {
    id: "vqa-attention",
    title: "注意力融合：让问题「看向」相关区域",
    takeaway: "把问题表示作为 Query 去查询图像区域特征，是多模态融合的核心机制——从早期的堆叠注意力到今天的交叉注意力一脉相承。",
    pipeline: ["问题编码为向量", "图像区域特征", "问题引导注意力加权", "融合特征", "答案分类"],
    paragraphs: [
      "早期 VQA 把 CNN 全局特征与问题向量拼接后送 MLP——融合是「平等」的，问题没有能力告诉模型「该看图的哪里」。SAN（Stacked Attention Networks，2016）引入问题引导的视觉注意力：问题向量作为查询，与每个图像区域的特征做内积得到相关性权重，加权求和得到「与问题相关的视觉向量」，再与问题向量融合。堆叠多层注意力可以完成多步推理（先找到狗、再在狗附近找飞盘）。",
      "缩放点积注意力 Attention(Q, K, V) = softmax(QKᵀ/√d_k)·V 是这一机制的标准化形式：问题作为 Q、图像区域作为 K 与 V。Transformer 出现后，VQA 普遍采用「图文拼接进同一个 Transformer」或「双塔编码 + 交叉注意力」两种架构。ViLT 证明可以完全不要卷积视觉编码器——图像 patch 线性投影后与文本 token 一起过单塔 Transformer，结构紧凑推理快。",
      "注意力机制在 VQA 中的价值不止于精度：注意力热图提供了「模型看哪里」的可解释视图，这对医疗、教育等需要可解释性的场景至关重要。",
    ],
    formulas: [
      {
        name: "缩放点积注意力",
        expression: "Attention(Q, K, V) = softmax(QKᵀ / √d_k)·V",
        latex: "\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V",
        note: "问题作 Query、图像区域作 Key/Value，实现问题引导的视觉聚焦。",
      },
    ],
    sources: [
      {
        label: "Yang et al., Stacked Attention Networks for Image Question Answering, CVPR 2016",
        note: "问题引导视觉注意力的代表",
        link: "https://arxiv.org/abs/1511.02274",
      },
      {
        label: "Kim et al., ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision, ICML 2021",
        note: "单塔纯 Transformer 多模态架构",
        link: "https://arxiv.org/abs/2102.03334",
      },
    ],
  },
  {
    id: "clip-vit",
    title: "CLIP 与 ViT：图文对齐与零样本识别",
    takeaway: "CLIP 用 4 亿图文对做对比学习，把图像与文本映射进同一嵌入空间——「分类」从此变成「检索最近邻文本」。",
    pipeline: ["图像编码器 + 文本编码器", "批内对比学习", "对齐的嵌入空间", "零样本预测", "开放词汇扩展"],
    paragraphs: [
      "ViT（2020）先解决了视觉编码器的形态问题：把图像切成 16×16 的 patch，每个 patch 线性投影成一个 token，加上位置编码后送标准 Transformer 编码器。「图像是 patch 序列」的表示让视觉可以完全复用 NLP 的架构、训练技巧与扩展规律（模型大、数据大、能力强的 scaling law）。ViT 在大数据量下超越 CNN，小数据下则不如——先验弱的代价。",
      "CLIP（2021）用对比学习对齐两个模态：一个 batch 内 N 张图与 N 条对应文本，N 个正确图文对是正样本，N²−N 个错误组合是负样本，双编码器（ViT 图像塔 + Transformer 文本塔）在 InfoNCE 损失下训练——正确对的余弦相似度被拉高、错误对被推低。4 亿图文对的海量监督让嵌入空间学到「视觉概念与语言概念的一一对应」。",
      "零样本分类是 CLIP 的招牌能力：把类别名写成模板（“a photo of a {class}”）编码成文本向量，图像向量与所有类别文本向量算余弦相似度，最大者即预测类别——不需要任何下游训练，ImageNet 零样本达到 76%。「开放词汇」由此成为可能：识别系统可以识别任何能写出名字的东西。平台的 clip_alignment 实验直观演示了图文相似度矩阵。",
    ],
    formulas: [
      {
        name: "对比学习目标",
        expression: "L = −log( exp(sim(i, t⁺)/τ) / Σ_j exp(sim(i, t_j)/τ) )",
        latex: "L = -\\log\\frac{\\exp(\\text{sim}(i,t^+)/\\tau)}{\\sum_j \\exp(\\text{sim}(i,t_j)/\\tau)}",
        note: "InfoNCE：批内正确配对为正样本，其余为负样本；τ 为温度。",
      },
    ],
    sources: [
      {
        label: "Dosovitskiy et al., An Image is Worth 16x16 Words (ViT), ICLR 2021",
        note: "patch 序列 + Transformer 的视觉骨干",
        link: "https://arxiv.org/abs/2010.11929",
      },
      {
        label: "Radford et al., Learning Transferable Visual Models From Natural Language Supervision (CLIP), ICML 2021",
        note: "图文对比学习与零样本迁移",
        link: "https://arxiv.org/abs/2103.00020",
      },
    ],
  },
  {
    id: "multimodal-llm",
    title: "多模态大模型：把视觉接入语言",
    takeaway: "VLM 的标准配方是「视觉编码器 + 投影层 + 语言模型」——视觉特征变成 LLM 能读懂的「外语 token」，开放式问答由此成立。",
    pipeline: ["视觉编码器提特征", "投影层对齐到语言空间", "视觉 token + 文本 token 拼接", "LLM 自回归生成", "开放式回答"],
    paragraphs: [
      "传统 VQA 的答案空间是封闭集合，多模态大模型（VLM）把答案生成开放到任意文本。BLIP-2 的两阶段方案压缩了训练成本：先冻结视觉编码器与 LLM，训练轻量 Q-Former（一组可学习查询向量通过交叉注意力从视觉特征中「提取」与语言相关的信息），再把 Q-Former 输出接入 LLM——相当于训练一个「视觉→语言」的翻译层。",
      "LLaVA 走更简单的路线：LLaVA-1.5 直接把视觉特征经两层 MLP 投影成 token 序列，与文本 token 拼接后送 LLM，用 GPT-4 生成的视觉对话数据微调。简单的投影层 + 高质量指令数据就能达到强性能，说明「语言模型本身具备多模态推理潜力，缺的只是对齐的输入表示」。",
      "对课程而言，VLM 的意义是任务的融合终点：检测、分割、识别、问答都可以统一成「视觉输入 → 语言输出」。SAM 用文本/点提示分割任意物体、CLIP 开放词汇分类、VLM 开放问答——视觉系统正从「专用模型组合」走向「通用基础模型 + 提示」。平台的 multimodal_fusion 与 vlm_lab 案例演示了融合链路与 VLM 问答。",
    ],
    sources: [
      {
        label: "Li et al., BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models, ICML 2023",
        note: "Q-Former 两阶段对齐",
        link: "https://arxiv.org/abs/2301.12597",
      },
      {
        label: "Liu et al., Improved Baselines with Visual Instruction Tuning (LLaVA-1.5), CVPR 2024",
        note: "MLP 投影 + 视觉指令微调",
        link: "https://arxiv.org/abs/2310.03744",
      },
    ],
  },
];
