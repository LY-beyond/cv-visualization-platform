/**
 * 通用 Three.js 舞台脚手架：场景 / 相机 / 渲染器 / 轨道控制 / 动画循环 / 自适应。
 * 视觉语言与 cnn/cnnScene.ts 一致：浅色背景、网格地面、环境光 + 半球光 + 平行光。
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface ThreeStageOptions {
  /** 浅色舞台背景渐变（CSS 颜色），默认空则透明由外层容器提供。 */
  background?: string;
  /** 相机初始距离系数，默认 1。 */
  zoom?: number;
  /** 相机俯角，默认 1.3。 */
  pitch?: number;
  /** 是否显示网格地面，默认 true。 */
  grid?: boolean;
  /** 画布的屏幕阅读器说明。 */
  description?: string;
  /** 点击（非拖拽）拾取对象时回调，返回 userData 或对象。 */
  onPick?: (object: THREE.Object3D | null) => void;
}

export interface ThreeStage {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
  root: THREE.Group;
  raycaster: THREE.Raycaster;
  pointer: THREE.Vector2;
  /** 每帧回调，传入 delta ms。 */
  tick: (cb: (delta: number) => void) => void;
  /** 重设默认视角（带过渡）。 */
  resetView: (target?: THREE.Vector3, distance?: number) => void;
  /** 拾取：返回命中对象（命中数组，按距离排序）。 */
  pick: (event: PointerEvent, targets: THREE.Object3D[], recursive?: boolean) => THREE.Object3D | null;
  dispose: () => void;
}

export function createThreeStage(container: HTMLElement, options: ThreeStageOptions = {}): ThreeStage {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 500);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(Math.max(1, container.clientWidth), Math.max(1, container.clientHeight));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);
  renderer.domElement.style.display = "block";
  renderer.domElement.style.touchAction = "none";
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute("role", "img");
  renderer.domElement.setAttribute(
    "aria-label",
    options.description ?? "三维交互场景。方向键旋转，Page Up 和 Page Down 缩放，Home 重置视角。",
  );
  renderer.domElement.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown PageUp PageDown Home");

  const controls = new OrbitControls(camera, renderer.domElement);
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  let reducedMotion = motionQuery.matches;
  controls.enableDamping = !reducedMotion;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.75;
  controls.zoomSpeed = 0.85;
  controls.panSpeed = 0.6;
  controls.minDistance = 3;
  controls.maxDistance = 80;

  const onMotionChange = () => {
    reducedMotion = motionQuery.matches;
    controls.enableDamping = !reducedMotion;
  };
  motionQuery.addEventListener("change", onMotionChange);

  const root = new THREE.Group();
  scene.add(root);

  scene.add(new THREE.AmbientLight(0xffffff, 0.92));
  scene.add(new THREE.HemisphereLight(0xffffff, 0xc7d2fe, 0.55));
  const directional = new THREE.DirectionalLight(0xffffff, 1.05);
  directional.position.set(6, 10, 12);
  scene.add(directional);

  if (options.grid !== false) {
    const grid = new THREE.GridHelper(24, 24, 0xcfdded, 0xe6eef8);
    grid.position.y = -3.2;
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.55;
    root.add(grid);
  }

  const lookTarget = new THREE.Vector3(0, 0, 0);
  const cameraTarget = new THREE.Vector3();

  function computeDistance(zoom = 1): number {
    const aspect = Math.max(0.55, container.clientWidth / Math.max(1, container.clientHeight));
    return (11 / (Math.tan((45 * Math.PI) / 360) * aspect)) * zoom;
  }

  const pitch = options.pitch ?? 1.3;
  let animFrames = 0;

  function resetView(target = new THREE.Vector3(0, 0, 0), distance?: number): void {
    const dist = distance ?? computeDistance(options.zoom ?? 1);
    cameraTarget.set(target.x + dist * 0.55, target.y + dist * pitch * 0.42, target.z + dist);
    lookTarget.copy(target);
    if (reducedMotion) {
      camera.position.copy(cameraTarget);
      controls.target.copy(lookTarget);
      controls.update();
      animFrames = 0;
    } else {
      animFrames = 60;
    }
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  const tickCallbacks: Array<(delta: number) => void> = [];
  const tick = (cb: (delta: number) => void) => {
    tickCallbacks.push(cb);
  };

  let pointerStart = { x: 0, y: 0 };
  function onPointerDown(e: PointerEvent) {
    pointerStart = { x: e.clientX, y: e.clientY };
  }
  function onPointerUp(e: PointerEvent) {
    const moved = Math.hypot(e.clientX - pointerStart.x, e.clientY - pointerStart.y);
    if (moved > 5 || !options.onPick) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(scene.children, true);
    options.onPick?.(hits.length > 0 ? hits[0].object : null);
  }
  function onKeyDown(event: KeyboardEvent): void {
    if (event.key === "Home") {
      event.preventDefault();
      resetView();
      return;
    }
    const offset = camera.position.clone().sub(controls.target);
    const spherical = new THREE.Spherical().setFromVector3(offset);
    if (event.key === "ArrowLeft") spherical.theta -= 0.12;
    else if (event.key === "ArrowRight") spherical.theta += 0.12;
    else if (event.key === "ArrowUp") spherical.phi -= 0.1;
    else if (event.key === "ArrowDown") spherical.phi += 0.1;
    else if (["PageUp", "+", "="].includes(event.key)) spherical.radius *= 0.9;
    else if (["PageDown", "-", "_"].includes(event.key)) spherical.radius *= 1.1;
    else return;
    event.preventDefault();
    spherical.phi = Math.max(0.12, Math.min(Math.PI - 0.12, spherical.phi));
    spherical.radius = Math.max(controls.minDistance, Math.min(controls.maxDistance, spherical.radius));
    camera.position.copy(controls.target).add(offset.setFromSpherical(spherical));
    controls.update();
  }

  renderer.domElement.addEventListener("pointerdown", onPointerDown);
  renderer.domElement.addEventListener("pointerup", onPointerUp);
  renderer.domElement.addEventListener("keydown", onKeyDown);

  function pick(event: PointerEvent, targets: THREE.Object3D[], recursive = false): THREE.Object3D | null {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(targets, recursive);
    return hits.length > 0 ? hits[0].object : null;
  }

  function resize(): void {
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);

  let lastTime = performance.now();
  let raf = 0;
  function animate(now: number): void {
    raf = requestAnimationFrame(animate);
    const delta = Math.min(50, now - lastTime);
    lastTime = now;
    if (animFrames > 0) {
      camera.position.lerp(cameraTarget, 0.08);
      controls.target.lerp(lookTarget, 0.08);
      animFrames -= 1;
    }
    controls.update();
    for (const cb of tickCallbacks) cb(delta);
    renderer.render(scene, camera);
  }

  resetView();
  camera.position.copy(cameraTarget);
  camera.lookAt(lookTarget);
  resize();
  raf = requestAnimationFrame(animate);

  function dispose(): void {
    cancelAnimationFrame(raf);
    observer.disconnect();
    renderer.domElement.removeEventListener("pointerdown", onPointerDown);
    renderer.domElement.removeEventListener("pointerup", onPointerUp);
    renderer.domElement.removeEventListener("keydown", onKeyDown);
    motionQuery.removeEventListener("change", onMotionChange);
    controls.dispose();
    scene.traverse((object) => {
      const mesh = object as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
      const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(material)) material.forEach((m) => m.dispose());
      else material?.dispose();
    });
    renderer.dispose();
    renderer.domElement.remove();
  }

  return { scene, camera, renderer, controls, root, raycaster, pointer, tick, resetView, pick, dispose };
}
