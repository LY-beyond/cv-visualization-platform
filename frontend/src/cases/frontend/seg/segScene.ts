/**
 * 分割 3D 特征空间舞台：把像素投到 RGB 立方体中，用点云展示聚类/割/盆地。
 * 复用 shared/threeStage 与 shared/vizPalette。
 */

import * as THREE from "three";

import { createThreeStage, type ThreeStage } from "../shared/threeStage";
import { clusterHex, makeLabelSprite } from "../shared/vizPalette";
import type { GraphCutResult, KMeansResult, WatershedResult } from "./segAlgorithms";

const SCALE = 4.2; // RGB 立方体半边长

function axisPos(value: number): number {
  return ((value / 255) - 0.5) * SCALE * 2;
}

function rgbToVec3(r: number, g: number, b: number): THREE.Vector3 {
  return new THREE.Vector3(axisPos(r), -axisPos(g), axisPos(b));
}

export interface SegSceneHandle {
  showKMeans: (rgba: Uint8ClampedArray, width: number, height: number, result: KMeansResult, snapshotIndex: number) => void;
  showGraphCut: (rgba: Uint8ClampedArray, width: number, height: number, result: GraphCutResult) => void;
  showWatershed: (rgba: Uint8ClampedArray, width: number, height: number, result: WatershedResult) => void;
  resetView: () => void;
  onPickCluster: (cb: (cluster: number | null) => void) => void;
  dispose: () => void;
}

export function createSegScene(container: HTMLElement): SegSceneHandle {
  const stage: ThreeStage = createThreeStage(container, {
    grid: true,
    description: "RGB 三维特征空间与分割结果点云。方向键旋转，Page Up 和 Page Down 缩放，Home 重置；分割类别与统计同时显示在实验面板中。",
  });
  const group = new THREE.Group();
  stage.root.add(group);

  // RGB 立方体线框 + 轴标签
  const cube = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(SCALE * 2, SCALE * 2, SCALE * 2)),
    new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.6 }),
  );
  group.add(cube);
  const rLabel = makeLabelSprite("R →", 0xef4444, 0.6);
  rLabel.position.set(SCALE * 1.1, 0, 0);
  group.add(rLabel);
  const gLabel = makeLabelSprite("↓ G", 0x22c55e, 0.6);
  gLabel.position.set(0, -SCALE * 1.1, 0);
  group.add(gLabel);
  const bLabel = makeLabelSprite("B ↑", 0x3b82f6, 0.6);
  bLabel.position.set(0, 0, SCALE * 1.1);
  group.add(bLabel);

  let pickCallback: ((cluster: number | null) => void) | null = null;
  const onPickCluster = (cb: (cluster: number | null) => void) => {
    pickCallback = cb;
  };

  function clearDynamic(): void {
    const removeList: THREE.Object3D[] = [];
    group.children.forEach((child) => {
      if (child.userData.dynamic) removeList.push(child);
    });
    for (const child of removeList) {
      group.remove(child);
      child.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.geometry) mesh.geometry.dispose();
        const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else mat?.dispose();
      });
    }
  }

  function markDynamic(obj: THREE.Object3D): THREE.Object3D {
    obj.userData.dynamic = true;
    return obj;
  }

  function addPointCloud(positions: Float32Array, colors: Float32Array, size = 0.13): void {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.92,
    });
    const points = new THREE.Points(geom, mat);
    group.add(markDynamic(points));
  }

  function subsample(count: number, max = 1400): number[] {
    const stride = Math.max(1, Math.floor(count / max));
    const indices: number[] = [];
    for (let i = 0; i < count; i += stride) indices.push(i);
    return indices;
  }

  stage.controls.addEventListener("start", () => {});
  // 用 stage 的 pick 做簇心拾取
  container.addEventListener("pointerup", (event) => {
    if (!pickCallback) return;
    const targets: THREE.Object3D[] = [];
    group.traverse((obj) => {
      if (obj.userData.pickable) targets.push(obj);
    });
    const hit = stage.pick(event, targets, true);
    pickCallback(hit ? (hit.userData.cluster as number) ?? null : null);
  });

  function showKMeans(rgba: Uint8ClampedArray, _width: number, _height: number, result: KMeansResult, snapshotIndex: number): void {
    clearDynamic();
    const snap = result.snapshots[Math.max(0, Math.min(result.snapshots.length - 1, snapshotIndex))];
    const indices = subsample(result.width * result.height);
    const positions = new Float32Array(indices.length * 3);
    const colors = new Float32Array(indices.length * 3);
    indices.forEach((idx, n) => {
      const p = idx * 4;
      const v = rgbToVec3(rgba[p], rgba[p + 1], rgba[p + 2]);
      positions[n * 3] = v.x;
      positions[n * 3 + 1] = v.y;
      positions[n * 3 + 2] = v.z;
      const label = snap.labels[idx];
      const hex = clusterHex(label);
      colors[n * 3] = ((hex >> 16) & 255) / 255;
      colors[n * 3 + 1] = ((hex >> 8) & 255) / 255;
      colors[n * 3 + 2] = (hex & 255) / 255;
    });
    addPointCloud(positions, colors, 0.14);

    // 簇心 + 轨迹
    const maxCount = Math.max(1, ...snap.counts);
    for (let c = 0; c < result.k; c += 1) {
      const trailPts: THREE.Vector3[] = [];
      const upto = Math.min(snapshotIndex + 1, result.snapshots.length);
      for (let s = 0; s < upto; s += 1) {
        const sn = result.snapshots[s];
        const off = c * result.dims;
        trailPts.push(rgbToVec3(sn.centers[off], sn.centers[off + 1], sn.centers[off + 2]));
      }
      if (trailPts.length > 1) {
        const geom = new THREE.BufferGeometry().setFromPoints(trailPts);
        const line = new THREE.Line(
          geom,
          new THREE.LineBasicMaterial({ color: clusterHex(c), transparent: true, opacity: 0.85 }),
        );
        group.add(markDynamic(line));
      }
      const head = trailPts[trailPts.length - 1];
      if (head) {
        const size = 0.22 + (snap.counts[c] / maxCount) * 0.28;
        const sphere = new THREE.Mesh(
          new THREE.SphereGeometry(size, 20, 20),
          new THREE.MeshStandardMaterial({ color: clusterHex(c), emissive: clusterHex(c), emissiveIntensity: 0.35, roughness: 0.4 }),
        );
        sphere.position.copy(head);
        sphere.userData.pickable = true;
        sphere.userData.cluster = c;
        group.add(markDynamic(sphere));
        const lbl = makeLabelSprite(`C${c + 1}`, clusterHex(c), 0.55);
        lbl.position.set(head.x, head.y + size + 0.35, head.z);
        group.add(markDynamic(lbl));
      }
    }
  }

  function showGraphCut(rgba: Uint8ClampedArray, width: number, height: number, result: GraphCutResult): void {
    clearDynamic();
    const count = width * height;
    const indices = subsample(count);
    const positions = new Float32Array(indices.length * 3);
    const colors = new Float32Array(indices.length * 3);
    const objHex = 0x10b981;
    const bgHex = 0x94a3b8;
    indices.forEach((idx, n) => {
      const p = idx * 4;
      const v = rgbToVec3(rgba[p], rgba[p + 1], rgba[p + 2]);
      positions[n * 3] = v.x;
      positions[n * 3 + 1] = v.y;
      positions[n * 3 + 2] = v.z;
      const hex = result.labels[idx] ? objHex : bgHex;
      colors[n * 3] = ((hex >> 16) & 255) / 255;
      colors[n * 3 + 1] = ((hex >> 8) & 255) / 255;
      colors[n * 3 + 2] = (hex & 255) / 255;
    });
    addPointCloud(positions, colors, 0.13);

    // 割线点高亮
    const cutPositions: number[] = [];
    for (let i = 0; i < count; i += 1) {
      if (result.boundary[i]) {
        const p = i * 4;
        const v = rgbToVec3(rgba[p], rgba[p + 1], rgba[p + 2]);
        cutPositions.push(v.x, v.y, v.z);
      }
    }
    if (cutPositions.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(cutPositions, 3));
      const cut = new THREE.Points(
        geom,
        new THREE.PointsMaterial({ color: 0xef4444, size: 0.22, sizeAttenuation: true }),
      );
      group.add(markDynamic(cut));
    }

    // S / T 节点（取种子平均色位置）
    const seedSphere = (seeds: number[], label: string, color: number, z: number) => {
      if (seeds.length === 0) return;
      let r = 0;
      let g = 0;
      let b = 0;
      for (const idx of seeds) {
        r += rgba[idx * 4];
        g += rgba[idx * 4 + 1];
        b += rgba[idx * 4 + 2];
      }
      const v = rgbToVec3(r / seeds.length, g / seeds.length, b / seeds.length);
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.42, 24, 24),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.5, transparent: true, opacity: 0.9 }),
      );
      sphere.position.set(v.x, v.y, z);
      sphere.userData.pickable = true;
      group.add(markDynamic(sphere));
      const lbl = makeLabelSprite(label, color, 0.6);
      lbl.position.set(v.x, v.y + 0.75, z);
      group.add(markDynamic(lbl));
    };
    seedSphere(result.objectSeeds, "S 前景", 0x10b981, SCALE * 0.9);
    seedSphere(result.bgSeeds, "T 背景", 0x64748b, -SCALE * 0.9);
  }

  function showWatershed(rgba: Uint8ClampedArray, width: number, height: number, result: WatershedResult): void {
    clearDynamic();
    const count = width * height;
    const indices = subsample(count);
    const positions = new Float32Array(indices.length * 3);
    const colors = new Float32Array(indices.length * 3);
    indices.forEach((idx, n) => {
      const p = idx * 4;
      const v = rgbToVec3(rgba[p], rgba[p + 1], rgba[p + 2]);
      positions[n * 3] = v.x;
      positions[n * 3 + 1] = v.y;
      positions[n * 3 + 2] = v.z;
      const label = result.labels[idx];
      const hex = label < 0 ? 0x0f172a : clusterHex(label);
      colors[n * 3] = ((hex >> 16) & 255) / 255;
      colors[n * 3 + 1] = ((hex >> 8) & 255) / 255;
      colors[n * 3 + 2] = (hex & 255) / 255;
    });
    addPointCloud(positions, colors, 0.14);

    // 山脊点高亮
    const ridgePositions: number[] = [];
    for (let i = 0; i < count; i += 1) {
      if (result.boundary[i]) {
        const p = i * 4;
        const v = rgbToVec3(rgba[p], rgba[p + 1], rgba[p + 2]);
        ridgePositions.push(v.x, v.y, v.z);
      }
    }
    if (ridgePositions.length > 0) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(ridgePositions, 3));
      const ridge = new THREE.Points(
        geom,
        new THREE.PointsMaterial({ color: 0x111827, size: 0.2, sizeAttenuation: true }),
      );
      group.add(markDynamic(ridge));
    }
  }

  return {
    showKMeans,
    showGraphCut,
    showWatershed,
    resetView: () => stage.resetView(new THREE.Vector3(0, 0, 0), 16),
    onPickCluster,
    dispose: () => stage.dispose(),
  };
}
