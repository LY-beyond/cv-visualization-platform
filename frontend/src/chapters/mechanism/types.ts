/**
 * 算法拆解内容模型：每个章节由若干算法专题组成，
 * 每个专题按「一句话点题 → 流程 → 逐步讲解 → 公式 → 课件图 → 论文出处」展开。
 * 图片仍复用 backend/storage/assets/course 下的课件图；
 * sources 只写可核实的论文与项目页，链接拿不准时留空（与后端模型卡约定一致）。
 */

export interface MechanismFormula {
  name: string;
  expression: string;
  /** 可选 KaTeX 表达式，优先于 expression 渲染 */
  latex?: string;
  note: string;
}

import type { DiagramSpec } from "./diagrams";

export interface MechanismFigure {
  /** 课件图路径；与 diagram 二选一 */
  src?: string;
  /** 自绘示意图（无版权图片可用时使用） */
  diagram?: DiagramSpec;
  caption: string;
  /** 图的详细解读：这张图在讲什么、和文字讲解的哪部分对应 */
  explanation: string;
  /** 图示来源：课件页或重绘依据的论文与图号；缺省按「课程课件」展示 */
  source?: string;
}

export interface MechanismSource {
  /** 参考文献条目，如 "Lowe, Distinctive Image Features from Scale-Invariant Keypoints, IJCV 2004" */
  label: string;
  /** 可选补充说明 */
  note?: string;
  /** 可直接打开的论文/项目页链接，未核实则留空 */
  link?: string;
}

export interface MechanismSection {
  /** 章节内唯一 id，用作锚点与测试键 */
  id: string;
  title: string;
  /** 一句话点题，渲染为强调条 */
  takeaway: string;
  /** 算法流程步骤，渲染为步骤条；2 步以上才有意义 */
  pipeline?: string[];
  /** 详细讲解段落，2~5 段 */
  paragraphs: string[];
  formulas?: MechanismFormula[];
  figures?: MechanismFigure[];
  /** 参考文献，至少 1 条 */
  sources: MechanismSource[];
}

export type MechanismContent = MechanismSection[];
