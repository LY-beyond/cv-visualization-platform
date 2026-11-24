/**
 * 对极几何与三角化：合成双目立体，投影矩阵 P = K[R|t]，基础矩阵 F，
 * 极线 l' = F x，三角化用两射线最近点中点（几何直观，无需 SVD）。
 */

export type Vec3 = [number, number, number];
export type Mat3 = number[][];

export const IMG_W = 320;
export const IMG_H = 240;
export const FOCAL = 520;
export const CX = IMG_W / 2;
export const CY = IMG_H / 2;

export function K(): Mat3 {
  return [[FOCAL, 0, CX], [0, FOCAL, CY], [0, 0, 1]];
}

function matMul3(A: Mat3, B: Mat3): Mat3 {
  const out: Mat3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i += 1) for (let j = 0; j < 3; j += 1) for (let k = 0; k < 3; k += 1) out[i][j] += A[i][k] * B[k][j];
  return out;
}
function transpose3(A: Mat3): Mat3 {
  return [[A[0][0], A[1][0], A[2][0]], [A[0][1], A[1][1], A[2][1]], [A[0][2], A[1][2], A[2][2]]];
}
function inv3(A: Mat3): Mat3 {
  const a = A;
  const det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  const f = 1 / det;
  return [
    [f * (a[1][1] * a[2][2] - a[1][2] * a[2][1]), f * (a[0][2] * a[2][1] - a[0][1] * a[2][2]), f * (a[0][1] * a[1][2] - a[0][2] * a[1][1])],
    [f * (a[1][2] * a[2][0] - a[1][0] * a[2][2]), f * (a[0][0] * a[2][2] - a[0][2] * a[2][0]), f * (a[0][2] * a[1][0] - a[0][0] * a[1][2])],
    [f * (a[1][0] * a[2][1] - a[1][1] * a[2][0]), f * (a[0][1] * a[2][0] - a[0][0] * a[2][1]), f * (a[0][0] * a[1][1] - a[0][1] * a[1][0])],
  ];
}
function matVec3(A: Mat3, v: Vec3): Vec3 {
  return [
    A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
    A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
    A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
  ];
}

export interface StereoRig {
  baseline: number;
  points3D: Vec3[];
  leftProj: Vec3[]; // 像素
  rightProj: Vec3[];
  F: Mat3;
  cameraLeft: Vec3;
  cameraRight: Vec3;
}

/** 生成一个合成 3D 点云（小屋轮廓 + 散点）并做双目投影。 */
export function buildStereo(baseline: number, jitter = 0): StereoRig {
  const points3D: Vec3[] = [];
  // 一个立方体线框的 8 顶点 + 中心散点
  const cube: Vec3[] = [];
  for (const x of [-1.2, 1.2]) for (const y of [-1, 1]) for (const z of [4, 6.2]) cube.push([x, y, z]);
  points3D.push(...cube);
  for (let i = 0; i < 10; i += 1) {
    points3D.push([(Math.sin(i * 1.7) * 1.5), (Math.cos(i * 1.3) * 1.2), 4.5 + (i % 3) * 0.6]);
  }
  const camL: Vec3 = [0, 0, 0];
  const camR: Vec3 = [baseline, 0, 0];
  const k = K();
  const project = (X: Vec3, cam: Vec3, addJitter: number): Vec3 => {
    const xc = X[0] - cam[0];
    const yc = X[1] - cam[1];
    const zc = X[2] - cam[2];
    if (zc <= 0.01) return [NaN, NaN, zc];
    let u = (FOCAL * xc) / zc + CX;
    let v = (FOCAL * yc) / zc + CY;
    if (addJitter) {
      u += (Math.random() - 0.5) * addJitter * 2;
      v += (Math.random() - 0.5) * addJitter * 2;
    }
    return [u, v, zc];
  };
  const leftProj = points3D.map((p) => project(p, camL, 0));
  const rightProj = points3D.map((p) => project(p, camR, jitter));
  // 基础矩阵 F = K⁻ᵀ [t]× R K⁻¹，R=I，t = -baseline·e_x
  const tSkew: Mat3 = [[0, 0, 0], [0, 0, baseline], [0, -baseline, 0]]; // [t]× 取 t=(baseline,0,0) 的等价（符号不影响极线几何约束验证）
  const Kinv = inv3(k);
  const F = matMul3(transpose3(Kinv), matMul3(tSkew, Kinv));
  return { baseline, points3D, leftProj, rightProj, F, cameraLeft: camL, cameraRight: camR };
}

/** 极线 l' = F·x，返回与图像边界的两个交点（用于绘制线段）。 */
export function epipolarLineEndpoints(F: Mat3, x: Vec3): [Vec3, Vec3] | null {
  const l = matVec3(F, x); // [a,b,c], 线方程 a u + b v + c = 0
  const [a, b, c] = l;
  const pts: Vec3[] = [];
  // 与四条边界求交
  const tryBoundary = (u: number, v: number) => {
    if (u >= 0 && u <= IMG_W && v >= 0 && v <= IMG_H) pts.push([u, v, 1]);
  };
  if (Math.abs(b) > 1e-9) {
    tryBoundary(0, (-c - a * 0) / b);
    tryBoundary(IMG_W, (-c - a * IMG_W) / b);
  }
  if (Math.abs(a) > 1e-9) {
    tryBoundary((-c - b * 0) / a, 0);
    tryBoundary((-c - b * IMG_H) / a, IMG_H);
  }
  if (pts.length < 2) return null;
  // 取相距最远的两点
  let best: [Vec3, Vec3] = [pts[0], pts[1]];
  let bestD = -1;
  for (let i = 0; i < pts.length; i += 1) {
    for (let j = i + 1; j < pts.length; j += 1) {
      const d = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2;
      if (d > bestD) {
        bestD = d;
        best = [pts[i], pts[j]];
      }
    }
  }
  return best;
}

/** 像素反投影到世界射线方向（左相机坐标系即世界，R=I）。 */
export function pixelRay(pixel: Vec3, cam: Vec3): { origin: Vec3; dir: Vec3 } {
  const x = (pixel[0] - CX) / FOCAL;
  const y = (pixel[1] - CY) / FOCAL;
  const dir: Vec3 = [x, y, 1];
  const n = Math.hypot(dir[0], dir[1], dir[2]);
  return { origin: cam, dir: [dir[0] / n, dir[1] / n, dir[2] / n] };
}

/** 两条射线最近点的中点 → 三角化结果；返回 3D 点与两射线间距。 */
export function triangulateClosest(ray1: { origin: Vec3; dir: Vec3 }, ray2: { origin: Vec3; dir: Vec3 }): { point: Vec3; gap: number } {
  const o1 = ray1.origin;
  const d1 = ray1.dir;
  const o2 = ray2.origin;
  const d2 = ray2.dir;
  const w0: Vec3 = [o1[0] - o2[0], o1[1] - o2[1], o1[2] - o2[2]];
  const a = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
  const b = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
  const c = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
  const d = d1[0] * w0[0] + d1[1] * w0[1] + d1[2] * w0[2];
  const e = d2[0] * w0[0] + d2[1] * w0[1] + d2[2] * w0[2];
  const denom = a * c - b * b;
  let s = 0;
  let t = 0;
  if (Math.abs(denom) > 1e-9) {
    s = (b * e - c * d) / denom;
    t = (a * e - b * d) / denom;
  }
  const p1: Vec3 = [o1[0] + s * d1[0], o1[1] + s * d1[1], o1[2] + s * d1[2]];
  const p2: Vec3 = [o2[0] + t * d2[0], o2[1] + t * d2[1], o2[2] + t * d2[2]];
  const gap = Math.hypot(p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]);
  return { point: [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, (p1[2] + p2[2]) / 2], gap };
}

export function projectPixel(X: Vec3, cam: Vec3): Vec3 {
  const zc = X[2] - cam[2];
  if (zc <= 0.01) return [NaN, NaN, zc];
  return [(FOCAL * (X[0] - cam[0])) / zc + CX, (FOCAL * (X[1] - cam[1])) / zc + CY, zc];
}

export function reprojectionError(X: Vec3, rig: StereoRig, pointIndex: number): { left: number; right: number } {
  const pL = projectPixel(X, rig.cameraLeft);
  const pR = projectPixel(X, rig.cameraRight);
  const oL = rig.leftProj[pointIndex];
  const oR = rig.rightProj[pointIndex];
  return {
    left: Math.hypot(pL[0] - oL[0], pL[1] - oL[1]),
    right: Math.hypot(pR[0] - oR[0], pR[1] - oR[1]),
  };
}
