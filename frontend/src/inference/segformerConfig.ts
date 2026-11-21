/** SegFormer 推理共享常量：模型参数、调色板与中文类别名。 */

export const SEGFORMER = {
  input: 512,
  mean: [0.485, 0.456, 0.406],
  std: [0.229, 0.224, 0.225],
  numClasses: 150,
  logits: [1, 150, 128, 128],
} as const;

/** 前 18 类固定配色，其余按色相散列，与参考站一致。 */
export const FALLBACK_PALETTE = [
  "#2563EB", "#EF4444", "#22C55E", "#F59E0B", "#8B5CF6", "#06B6D4",
  "#84CC16", "#EC4899", "#14B8A6", "#64748B", "#F97316", "#0EA5E9",
  "#A855F7", "#10B981", "#EAB308", "#F43F5E", "#6366F1", "#0891B2",
];

export function colorForClass(id: number): string {
  if (id < FALLBACK_PALETTE.length) return FALLBACK_PALETTE[id];
  return `hsl(${(id * 47) % 360} 72% 48%)`;
}

/** 常用 ADE20K 类别的中文名，未收录的保留英文原名。 */
export const CLASS_CN: Record<string, string> = {
  wall: "墙面", building: "建筑", sky: "天空", floor: "地面", tree: "树木",
  ceiling: "天花板", road: "道路", bed: "床", windowpane: "窗户", grass: "草地",
  cabinet: "柜子", sidewalk: "人行道", person: "人", earth: "土地", door: "门",
  table: "桌子", mountain: "山", plant: "植物", curtain: "窗帘", chair: "椅子",
  car: "汽车", water: "水面", painting: "画作", sofa: "沙发", shelf: "货架",
  house: "房屋", sea: "海洋", mirror: "镜子", rug: "地毯", field: "田野",
  armchair: "扶手椅", seat: "座位", fence: "围栏", desk: "书桌", rock: "岩石",
  wardrobe: "衣柜", lamp: "灯具", bathtub: "浴缸", railing: "栏杆", cushion: "靠垫",
  box: "箱子", column: "柱子", signboard: "招牌", counter: "柜台", sand: "沙地",
  sink: "水槽", skyscraper: "摩天楼", refrigerator: "冰箱", stairs: "楼梯",
  river: "河流", bridge: "桥梁", bookcase: "书架", flower: "花", book: "书",
  bench: "长椅", computer: "电脑", boat: "船", bus: "公交车", truck: "卡车",
  tower: "塔", streetlight: "路灯", airplane: "飞机", bicycle: "自行车",
  "traffic light": "交通灯", pole: "电线杆", food: "食物", flag: "旗帜",
};

export function classCn(name: string): string {
  return CLASS_CN[name.trim()] ?? name.trim();
}

export interface ModelLoadInfo {
  backend: "webgpu" | "wasm";
  inputNames: string[];
  outputNames: string[];
  inputSize: { width: number; height: number };
  classCount: number;
  modelName: string;
}

export interface SegformerSampleClass {
  id: number;
  name: string;
  cn: string;
  color: string;
}

export interface SegformerSampleRegion {
  class: string;
  polygon: [number, number][];
  probability: number;
}

export interface SegformerSample {
  id: string;
  name: string;
  image: string;
  width: number;
  height: number;
  miou: number;
  classes: SegformerSampleClass[];
  regions: SegformerSampleRegion[];
}

const assetsRoot = `${import.meta.env.BASE_URL.replace(/\/$/, "")}/models/segformer_samples`;

export async function loadSegformerSamples(): Promise<SegformerSample[]> {
  const response = await fetch(`${assetsRoot}/samples.json`);
  if (!response.ok) throw new Error("示例清单缺失：models/segformer_samples/samples.json");
  const payload = (await response.json()) as { samples: SegformerSample[] };
  return payload.samples.map((sample) => ({
    ...sample,
    image: `${assetsRoot}/${sample.id}.jpg`,
  }));
}
