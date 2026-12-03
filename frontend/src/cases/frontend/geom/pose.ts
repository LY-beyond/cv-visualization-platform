/**
 * 相机位姿与投影的纯函数。
 *
 * 位姿统一采用 Viser 风格的表达：position + wxyz 四元数（相机 → 世界），
 * 相机坐标系遵循针孔模型约定：X 向右、Y 向下、Z 向前。
 * 供 geomScene、CameraModelLab、ProjectionMatrixLab 共用，避免各处重复推导
 * 视锥、反投影射线与 K[R|t] 投影链。
 */

export type Vec3 = [number, number, number];
export type Mat3 = number[][];
/** 四元数顺序为 w, x, y, z，与 Three.js / Viser 的 wxyz 约定一致。 */
export type Quat = [number, number, number, number];

export interface CameraPose {
  /** 相机光心在世界坐标系中的位置 */
  position: Vec3;
  /** 相机到世界的旋转，wxyz */
  quaternion: Quat;
}

export interface Intrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface ProjectionResult {
  camera: Vec3;
  normalized: [number, number];
  u: number;
  v: number;
  /** 相机坐标系下的深度 Zc；<=0 表示点在相机后方 */
  depth: number;
  valid: boolean;
}

export const IDENTITY_QUAT: Quat = [1, 0, 0, 0];

export const vec3 = (x: number, y: number, z: number): Vec3 => [x, y, z];

export function addVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function subVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scaleVec3(v: Vec3, scale: number): Vec3 {
  return [v[0] * scale, v[1] * scale, v[2] * scale];
}

export function normalizeVec3(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]);
  if (length < 1e-12) return [0, 0, 0];
  return [v[0] / length, v[1] / length, v[2] / length];
}

export function crossVec3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/** 四元数（wxyz）→ 3×3 旋转矩阵，相机 → 世界。 */
export function quaternionToRotation([w, x, y, z]: Quat): Mat3 {
  const xx = 2 * x * x;
  const yy = 2 * y * y;
  const zz = 2 * z * z;
  const xy = 2 * x * y;
  const xz = 2 * x * z;
  const yz = 2 * y * z;
  const wx = 2 * w * x;
  const wy = 2 * w * y;
  const wz = 2 * w * z;
  return [
    [1 - (yy + zz), xy - wz, xz + wy],
    [xy + wz, 1 - (xx + zz), yz - wx],
    [xz - wy, yz + wx, 1 - (xx + yy)],
  ];
}

/** 3×3 旋转矩阵 → 四元数（wxyz）；输入接近正交时结果稳定。 */
export function rotationToQuaternion(matrix: Mat3): Quat {
  const [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = matrix;
  const trace = m00 + m11 + m22;
  let w: number;
  let x: number;
  let y: number;
  let z: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const length = Math.hypot(w, x, y, z) || 1;
  return [w / length, x / length, y / length, z / length];
}

export function rotateVec3(quaternion: Quat, v: Vec3): Vec3 {
  return applyMat3(quaternionToRotation(quaternion), v);
}

export function applyMat3(matrix: Mat3, v: Vec3): Vec3 {
  return [
    matrix[0][0] * v[0] + matrix[0][1] * v[1] + matrix[0][2] * v[2],
    matrix[1][0] * v[0] + matrix[1][1] * v[1] + matrix[1][2] * v[2],
    matrix[2][0] * v[0] + matrix[2][1] * v[1] + matrix[2][2] * v[2],
  ];
}

export function transpose3(matrix: Mat3): Mat3 {
  return [
    [matrix[0][0], matrix[1][0], matrix[2][0]],
    [matrix[0][1], matrix[1][1], matrix[2][1]],
    [matrix[0][2], matrix[1][2], matrix[2][2]],
  ];
}

/** 相机位姿 → 世界到相机的 [R|t] 外参。 */
export function extrinsicsFromPose(pose: CameraPose): { rotation: Mat3; translation: Vec3 } {
  const rotation = transpose3(quaternionToRotation(pose.quaternion));
  const rotated = applyMat3(rotation, pose.position);
  return {
    rotation,
    translation: [-rotated[0], -rotated[1], -rotated[2]],
  };
}

/** 世界点 → 相机坐标（相机朝向 +Z）。 */
export function worldToCamera(pose: CameraPose, world: Vec3): Vec3 {
  return rotateVec3(invertQuaternion(pose.quaternion), subVec3(world, pose.position));
}

export function cameraToWorld(pose: CameraPose, camera: Vec3): Vec3 {
  return addVec3(rotateVec3(pose.quaternion, camera), pose.position);
}

export function invertQuaternion([w, x, y, z]: Quat): Quat {
  const lengthSq = w * w + x * x + y * y + z * z || 1;
  return [w / lengthSq, -x / lengthSq, -y / lengthSq, -z / lengthSq];
}

/** 由焦距与图像尺寸构造内参；主点默认在图像中心。 */
export function intrinsicsFromFocal(
  focal: number,
  width: number,
  height: number,
  cx = width / 2,
  cy = height / 2,
): Intrinsics {
  return { fx: focal, fy: focal, cx, cy, width, height };
}

/** 传感器半宽 / 半高：W = 2f·tan(FOV/2)。 */
export function sensorHalfExtent(focal: number, fovDeg: number): number {
  return focal * Math.tan((fovDeg * Math.PI) / 360);
}

/** 单个相机坐标点 → 像素坐标（不做边界裁剪）。 */
export function projectCameraPoint(K: Intrinsics, point: Vec3): ProjectionResult {
  const depth = point[2];
  if (!Number.isFinite(depth) || depth <= 1e-9) {
    return {
      camera: point,
      normalized: [Number.NaN, Number.NaN],
      u: Number.NaN,
      v: Number.NaN,
      depth,
      valid: false,
    };
  }
  const x = point[0] / depth;
  const y = point[1] / depth;
  return {
    camera: point,
    normalized: [x, y],
    u: K.fx * x + K.cx,
    v: K.fy * y + K.cy,
    depth,
    valid: true,
  };
}

/** 世界点 → 像素坐标，内部完成 pose 逆变换与内参投影。 */
export function projectWithPose(pose: CameraPose, K: Intrinsics, world: Vec3): ProjectionResult {
  return projectCameraPoint(K, worldToCamera(pose, world));
}

/** 世界点 → 像素坐标，直接使用 [R|t] 外参，便于投影矩阵实验室逐步展示。 */
export function projectWithExtrinsics(
  world: Vec3,
  rotation: Mat3,
  translation: Vec3,
  K: Intrinsics,
): ProjectionResult {
  const camera = addVec3(applyMat3(rotation, world), translation);
  return projectCameraPoint(K, camera);
}

/**
 * 像素 → 相机坐标系下的射线方向（未归一化，z=1）。
 * 与 projectCameraPoint 互为逆运算：projectCameraPoint(K, cameraToWorld(pose, ray)) 回到该像素。
 */
export function pixelRayCamera(K: Intrinsics, u: number, v: number): Vec3 {
  return [(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1];
}

/** 像素 → 世界射线：起点为光心，方向为单位向量。 */
export function pixelRayWorld(
  pose: CameraPose,
  K: Intrinsics,
  u: number,
  v: number,
): { origin: Vec3; direction: Vec3 } {
  const local = pixelRayCamera(K, u, v);
  return {
    origin: pose.position,
    direction: normalizeVec3(rotateVec3(pose.quaternion, local)),
  };
}

/** 世界射线上距光心 distance 的端点，便于绘制射线。 */
export function rayEndpoint(
  pose: CameraPose,
  K: Intrinsics,
  u: number,
  v: number,
  distance: number,
): Vec3 {
  const { origin, direction } = pixelRayWorld(pose, K, u, v);
  return addVec3(origin, scaleVec3(direction, distance));
}

/** 视锥近平面四角（相机坐标），顺序为左上、右上、右下、左下。 */
export function frustumCornersCamera(K: Intrinsics, near: number): Vec3[] {
  return [
    [(0 - K.cx) / K.fx * near, (0 - K.cy) / K.fy * near, near],
    [(K.width - K.cx) / K.fx * near, (0 - K.cy) / K.fy * near, near],
    [(K.width - K.cx) / K.fx * near, (K.height - K.cy) / K.fy * near, near],
    [(0 - K.cx) / K.fx * near, (K.height - K.cy) / K.fy * near, near],
  ];
}

/** 视锥线框：返回世界坐标下的线段端点对。far 缺省时只画光心射线与近平面矩形。 */
export function frustumSegments(
  pose: CameraPose,
  K: Intrinsics,
  near: number,
  far?: number,
): Array<[Vec3, Vec3]> {
  const nearCorners = frustumCornersCamera(K, near).map((corner) => cameraToWorld(pose, corner));
  const segments: Array<[Vec3, Vec3]> = [];
  for (const corner of nearCorners) segments.push([pose.position, corner]);
  for (let i = 0; i < 4; i += 1) {
    segments.push([nearCorners[i], nearCorners[(i + 1) % 4]]);
  }

  if (far !== undefined && far > near) {
    const farCorners = frustumCornersCamera(K, far).map((corner) => cameraToWorld(pose, corner));
    for (let i = 0; i < 4; i += 1) {
      segments.push([nearCorners[i], farCorners[i]]);
      segments.push([farCorners[i], farCorners[(i + 1) % 4]]);
    }
  }
  return segments;
}

/** 构造朝向目标点的位姿：相机 +Z 指向 target，up 决定滚转。 */
export function lookAtPose(position: Vec3, target: Vec3, up: Vec3 = [0, 1, 0]): CameraPose {
  const forward = normalizeVec3(subVec3(target, position));
  const right = normalizeVec3(crossVec3(forward, up));
  const trueUp = crossVec3(right, forward);
  const rotation: Mat3 = [
    [right[0], trueUp[0], forward[0]],
    [right[1], trueUp[1], forward[1]],
    [right[2], trueUp[2], forward[2]],
  ];
  return { position, quaternion: rotationToQuaternion(rotation) };
}

/** 判断像素是否落在图像范围内。 */
export function insideImage(K: Intrinsics, u: number, v: number): boolean {
  return u >= 0 && u <= K.width && v >= 0 && v <= K.height;
}
