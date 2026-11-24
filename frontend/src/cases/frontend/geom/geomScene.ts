/**
 * 对极几何 / 三角化的 3D 舞台：点云、双目相机视锥、反投影射线、基线。
 */

import * as THREE from "three";

import { createThreeStage, type ThreeStage } from "../shared/threeStage";
import { CX, CY, FOCAL, IMG_H, IMG_W, type StereoRig, type Vec3 } from "./geomAlgorithms";

export interface GeomSceneHandle {
  update: (rig: StereoRig, selected: number, triPoint: Vec3 | null, mode: "epipolar" | "triangulation", jitter: number) => void;
  updateCloud: (points: Vec3[]) => void;
  resetView: () => void;
  dispose: () => void;
}

export function createGeomScene(container: HTMLElement): GeomSceneHandle {
  const stage: ThreeStage = createThreeStage(container, {
    grid: true,
    description: "双目相机、反投影射线与三维点云场景。方向键旋转，Page Up 和 Page Down 缩放，Home 重置；数值结果同时显示在实验面板中。",
  });
  const group = new THREE.Group();
  stage.root.add(group);

  const clearDynamic = () => {
    const remove: THREE.Object3D[] = [];
    group.children.forEach((c) => {
      if (c.userData.dynamic) remove.push(c);
    });
    for (const c of remove) {
      group.remove(c);
      c.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.geometry) m.geometry.dispose();
      });
    }
  };

  const frustum = (cam: Vec3, color: number) => {
    const nearZ = 3;
    const hw = ((IMG_W / 2) / FOCAL) * nearZ;
    const hh = ((IMG_H / 2) / FOCAL) * nearZ;
    const corners: Vec3[] = [
      [cam[0] - hw, cam[1] - hh, cam[2] + nearZ],
      [cam[0] + hw, cam[1] - hh, cam[2] + nearZ],
      [cam[0] + hw, cam[1] + hh, cam[2] + nearZ],
      [cam[0] - hw, cam[1] + hh, cam[2] + nearZ],
    ];
    const g = new THREE.Group();
    const pts: THREE.Vector3[] = [];
    for (const c of corners) {
      pts.push(new THREE.Vector3(cam[0], cam[1], cam[2]));
      pts.push(new THREE.Vector3(c[0], c[1], c[2]));
    }
    // 闭合近平面
    for (let i = 0; i < 4; i += 1) {
      pts.push(new THREE.Vector3(corners[i][0], corners[i][1], corners[i][2]));
      pts.push(new THREE.Vector3(corners[(i + 1) % 4][0], corners[(i + 1) % 4][1], corners[(i + 1) % 4][2]));
    }
    const line = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.7 }),
    );
    g.add(line);
    const marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.1, 12, 12),
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.5 }),
    );
    marker.position.set(cam[0], cam[1], cam[2]);
    g.add(marker);
    g.userData.dynamic = true;
    return g;
  };

  const update: GeomSceneHandle["update"] = (rig, selected, triPoint, mode, jitter) => {
    clearDynamic();
    group.add(frustum(rig.cameraLeft, 0x3b82f6));
    group.add(frustum(rig.cameraRight, 0xf97316));

    // 基线
    const baseLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(rig.cameraLeft[0], rig.cameraLeft[1], rig.cameraLeft[2]),
        new THREE.Vector3(rig.cameraRight[0], rig.cameraRight[1], rig.cameraRight[2]),
      ]),
      new THREE.LineDashedMaterial({ color: 0x94a3b8, dashSize: 0.12, gapSize: 0.08, transparent: true, opacity: 0.8 }),
    );
    baseLine.computeLineDistances();
    baseLine.userData.dynamic = true;
    group.add(baseLine);

    // 点云
    const positions = new Float32Array(rig.points3D.length * 3);
    const colors = new Float32Array(rig.points3D.length * 3);
    rig.points3D.forEach((p, i) => {
      positions[i * 3] = p[0];
      positions[i * 3 + 1] = p[1];
      positions[i * 3 + 2] = p[2];
      const sel = i === selected;
      colors[i * 3] = sel ? 1 : 0.6;
      colors[i * 3 + 1] = sel ? 0.2 : 0.65;
      colors[i * 3 + 2] = sel ? 0.2 : 0.95;
    });
    const cloud = new THREE.Points(
      new THREE.BufferGeometry()
        .setAttribute("position", new THREE.BufferAttribute(positions, 3))
        .setAttribute("color", new THREE.BufferAttribute(colors, 3)),
      new THREE.PointsMaterial({ size: 0.16, vertexColors: true, sizeAttenuation: true }),
    );
    cloud.userData.dynamic = true;
    group.add(cloud);

    if (selected >= 0 && selected < rig.points3D.length) {
      const X = rig.points3D[selected];
      // 反投影射线：左相机→观测像素方向，右相机→观测像素方向
      const leftDir = [
        (rig.leftProj[selected][0] - CX) / FOCAL,
        (rig.leftProj[selected][1] - CY) / FOCAL,
        1,
      ];
      const ln = Math.hypot(leftDir[0], leftDir[1], leftDir[2]);
      const rightDir = [
        (rig.rightProj[selected][0] - CX) / FOCAL,
        (rig.rightProj[selected][1] - CY) / FOCAL,
        1,
      ];
      const rn = Math.hypot(rightDir[0], rightDir[1], rightDir[2]);
      const far = 14;
      const makeRay = (origin: Vec3, dir: number[], len: number, color: number) => {
        const pts = [
          new THREE.Vector3(origin[0], origin[1], origin[2]),
          new THREE.Vector3(origin[0] + (dir[0] / len) * far, origin[1] + (dir[1] / len) * far, origin[2] + (dir[2] / len) * far),
        ];
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color }));
        line.userData.dynamic = true;
        group.add(line);
      };
      makeRay(rig.cameraLeft, leftDir, ln, 0x3b82f6);
      makeRay(rig.cameraRight, rightDir, rn, 0xf97316);

      // 选中 3D 点
      const selSphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.14, 16, 16),
        new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0xef4444, emissiveIntensity: 0.4 }),
      );
      selSphere.position.set(X[0], X[1], X[2]);
      selSphere.userData.dynamic = true;
      group.add(selSphere);

      // 三角化结果点
      if (triPoint) {
        const tri = new THREE.Mesh(
          new THREE.SphereGeometry(0.12, 16, 16),
          new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x10b981, emissiveIntensity: 0.6 }),
        );
        tri.position.set(triPoint[0], triPoint[1], triPoint[2]);
        tri.userData.dynamic = true;
        group.add(tri);
      }
    }
    void jitter;
    void mode;
  };

  return {
    update,
    updateCloud: (points) => {
      clearDynamic();
      if (points.length === 0) return;
      // 真实重建点云只有相对尺度：居中并缩放到固定视野，避免相机参数未知导致不可见。
      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (const p of points) {
        cx += p[0];
        cy += p[1];
        cz += p[2];
      }
      cx /= points.length;
      cy /= points.length;
      cz /= points.length;
      let extent = 0;
      for (const p of points) {
        extent = Math.max(extent, Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz));
      }
      const scale = extent > 1e-9 ? 6 / extent : 1;
      const positions = new Float32Array(points.length * 3);
      points.forEach((p, i) => {
        positions[i * 3] = (p[0] - cx) * scale;
        positions[i * 3 + 1] = (p[1] - cy) * scale;
        positions[i * 3 + 2] = (p[2] - cz) * scale;
      });
      const cloud = new THREE.Points(
        new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(positions, 3)),
        new THREE.PointsMaterial({ color: 0x2563eb, size: 0.14, sizeAttenuation: true }),
      );
      cloud.userData.dynamic = true;
      group.add(cloud);
      const origin = new THREE.Mesh(
        new THREE.SphereGeometry(0.12, 12, 12),
        new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0xef4444, emissiveIntensity: 0.5 }),
      );
      origin.userData.dynamic = true;
      group.add(origin);
    },
    resetView: () => stage.resetView(new THREE.Vector3(0, 0, 5), 14),
    dispose: () => stage.dispose(),
  };
}
