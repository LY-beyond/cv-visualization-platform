import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../../api/types";
import CaseFrame from "../../CaseFrame";
import {
  HASH_SIZE,
  LOW_FREQ,
  hashFromImageData,
  hashHex,
  hammingDistance,
  similarity,
  type PerceptualHash,
} from "./phash";

type SceneKind = "base" | "shift" | "other" | "flat";

const SCENES: { value: SceneKind; label: string; note: string }[] = [
  { value: "base", label: "合成场景 A", note: "基准画面：渐变背景 + 三个几何体" },
  { value: "shift", label: "A 的轻微变化", note: "同一场景平移约 6 px 并整体提亮" },
  { value: "other", label: "另一个场景", note: "换布局与配色，应判为不同画面" },
  { value: "flat", label: "纯色背景", note: "均匀画面：低频几乎全零，容易误判" },
];

const CANVAS_SIZE = 160;

function drawSynthetic(ctx: CanvasRenderingContext2D, kind: SceneKind) {
  ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  if (kind === "flat") {
    ctx.fillStyle = "#cbd5e1";
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    return;
  }
  const offset = kind === "shift" ? 6 : 0;
  const brightness = kind === "shift" ? 16 : 0;
  const palette = kind === "other"
    ? ["#f97316", "#0f766e", "#7c3aed"]
    : ["#1d4ed8", "#dc2626", "#047857"];

  const gradient = ctx.createLinearGradient(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  gradient.addColorStop(0, `rgb(${30 + brightness}, ${41 + brightness}, ${59 + brightness})`);
  gradient.addColorStop(1, `rgb(${71 + brightness}, ${85 + brightness}, ${105 + brightness})`);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

  const shapes = kind === "other"
    ? [
        { x: 16, y: 96, w: 120, h: 40, color: palette[0] },
        { x: 104, y: 20, w: 40, h: 56, color: palette[1] },
        { x: 24, y: 24, w: 28, h: 28, color: palette[2] },
      ]
    : [
        { x: 18, y: 30, w: 70, h: 46, color: palette[0] },
        { x: 96, y: 52, w: 46, h: 46, color: palette[1] },
        { x: 46, y: 96, w: 60, h: 38, color: palette[2] },
      ];

  shapes.forEach((shape) => {
    ctx.fillStyle = shape.color;
    ctx.fillRect(shape.x + offset, shape.y + offset, shape.w, shape.h);
  });
  ctx.strokeStyle = "rgba(248,250,252,0.75)";
  ctx.lineWidth = 2;
  ctx.strokeRect(8 + offset, 8 + offset, CANVAS_SIZE - 16, CANVAS_SIZE - 16);
}

function readHash(canvas: HTMLCanvasElement | null): PerceptualHash | null {
  const ctx = canvas?.getContext("2d", { willReadFrequently: true });
  if (!canvas || !ctx) return null;
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return hashFromImageData(data, canvas.width, canvas.height);
}

function BitGrid({ hash }: { hash: Uint8Array }) {
  return (
    <div className="grid grid-cols-8 gap-0.5" aria-label="64 位指纹">
      {Array.from(hash).map((bit, index) => (
        <span
          key={index}
          className={`aspect-square rounded-[2px] ${bit ? "bg-brand-500" : "bg-slate-200 dark:bg-slate-700"}`}
          title={`bit ${index}: ${bit}`}
        />
      ))}
    </div>
  );
}

export default function PhashLab({ meta }: { meta: CaseMeta }) {
  const [sceneA, setSceneA] = useState<SceneKind>("base");
  const [sceneB, setSceneB] = useState<SceneKind>("shift");
  const [imageA, setImageA] = useState<ImageBitmap | null>(null);
  const [imageB, setImageB] = useState<ImageBitmap | null>(null);
  const [threshold, setThreshold] = useState(8);
  const [hashA, setHashA] = useState<PerceptualHash | null>(null);
  const [hashB, setHashB] = useState<PerceptualHash | null>(null);
  const canvasARef = useRef<HTMLCanvasElement | null>(null);
  const canvasBRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasARef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    if (imageA) {
      canvas.width = CANVAS_SIZE;
      canvas.height = CANVAS_SIZE;
      ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      ctx.drawImage(imageA, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
    } else {
      canvas.width = CANVAS_SIZE;
      canvas.height = CANVAS_SIZE;
      drawSynthetic(ctx, sceneA);
    }
    setHashA(readHash(canvas));
  }, [sceneA, imageA]);

  useEffect(() => {
    const canvas = canvasBRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    if (imageB) {
      canvas.width = CANVAS_SIZE;
      canvas.height = CANVAS_SIZE;
      ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      ctx.drawImage(imageB, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
    } else {
      canvas.width = CANVAS_SIZE;
      canvas.height = CANVAS_SIZE;
      drawSynthetic(ctx, sceneB);
    }
    setHashB(readHash(canvas));
  }, [sceneB, imageB]);

  const upload = useCallback(async (file: File | null, side: "a" | "b") => {
    if (!file) return;
    const bitmap = await createImageBitmap(file);
    if (side === "a") {
      setImageA((previous) => {
        previous?.close();
        return bitmap;
      });
    } else {
      setImageB((previous) => {
        previous?.close();
        return bitmap;
      });
    }
  }, []);

  useEffect(() => () => {
    imageA?.close();
    imageB?.close();
  }, [imageA, imageB]);

  const distance = useMemo(
    () => (hashA && hashB ? hammingDistance(hashA.hash, hashB.hash) : null),
    [hashA, hashB],
  );
  const rate = useMemo(
    () => (hashA && hashB ? similarity(hashA.hash, hashB.hash) : null),
    [hashA, hashB],
  );
  const skipped = distance !== null && distance <= threshold;

  const scenes = [sceneA, sceneB];
  const scenesMeta = scenes.map((kind) => SCENES.find((item) => item.value === kind) ?? SCENES[0]);

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <section className="space-y-3">
          <div className="grid gap-3 sm:grid-cols-2">
            {([
              { side: "a" as const, canvas: canvasARef, scene: sceneA, setScene: setSceneA, hash: hashA, image: imageA, label: "画面 A" },
              { side: "b" as const, canvas: canvasBRef, scene: sceneB, setScene: setSceneB, hash: hashB, image: imageB, label: "画面 B" },
            ]).map((item) => (
              <div key={item.side} className="space-y-2 rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
                <div className="flex items-center justify-between">
                  <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">{item.label}</p>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                    {item.hash ? hashHex(item.hash.hash) : "—"}
                  </span>
                </div>
                <div className="overflow-hidden rounded-xl bg-slate-950">
                  <canvas ref={item.canvas} className="block aspect-square w-full" aria-label={`${item.label} 预览`} />
                </div>
                <select
                  value={item.scene}
                  onChange={(event) => {
                    if (item.side === "a") setImageA(null);
                    else setImageB(null);
                    item.setScene(event.target.value as SceneKind);
                  }}
                  className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  {SCENES.map((scene) => (
                    <option key={scene.value} value={scene.value}>{scene.label}</option>
                  ))}
                </select>
                <label className="block text-[11px] text-slate-500 dark:text-slate-400">
                  上传图片替换
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(event) => void upload(event.target.files?.[0] ?? null, item.side)}
                    className="mt-1 block w-full text-[11px]"
                  />
                </label>
                {item.image && (
                  <button
                    type="button"
                    onClick={() => (item.side === "a" ? setImageA(null) : setImageB(null))}
                    className="text-[11px] text-brand-600 hover:underline dark:text-brand-300"
                  >
                    恢复合成画面
                  </button>
                )}
              </div>
            ))}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">
                汉明距离 <b className="font-mono text-brand-600 dark:text-brand-300">{distance ?? "—"}</b> / 64
              </p>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                相似度 {rate === null ? "—" : `${(rate * 100).toFixed(1)}%`}
              </p>
              <span className={`rounded-full px-2.5 py-0.5 text-[11px] ${skipped ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300" : "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300"}`}>
                {skipped ? "判定：同一画面 → 可跳过推理" : "判定：不同画面 → 需要推理"}
              </span>
            </div>
            <label className="mt-2 block text-xs text-slate-500 dark:text-slate-400">
              跳过阈值（汉明距离 ≤ 阈值即视为未变化） <b className="font-mono text-slate-700 dark:text-slate-200">{threshold}</b>
              <input
                type="range"
                min={0}
                max={24}
                step={1}
                value={threshold}
                onChange={(event) => setThreshold(Number(event.target.value))}
                className="mt-1 w-full"
              />
            </label>
            <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
              阈值是场景相关参数：画面越复杂，同一场景的正常抖动距离越大；纯色画面则相反。
              这里显示的是当前输入下的实测值，不能当作通用指标。
            </p>
          </div>
        </section>

        <aside className="space-y-3">
          <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">64 位指纹</p>
            <div className="mt-2 grid grid-cols-2 gap-3">
              <div>
                <p className="mb-1 text-[11px] text-slate-400">A</p>
                {hashA ? <BitGrid hash={hashA.hash} /> : <p className="text-xs text-slate-400">—</p>}
              </div>
              <div>
                <p className="mb-1 text-[11px] text-slate-400">B</p>
                {hashB ? <BitGrid hash={hashB.hash} /> : <p className="text-xs text-slate-400">—</p>}
              </div>
            </div>
            <dl className="mt-3 space-y-1 text-[11px] text-slate-500 dark:text-slate-400">
              <div className="flex justify-between">
                <dt>DC 分量（不参与中值）</dt>
                <dd className="font-mono">A {(hashA?.dc ?? 0).toFixed(1)} · B {(hashB?.dc ?? 0).toFixed(1)}</dd>
              </div>
              <div className="flex justify-between">
                <dt>中值阈值</dt>
                <dd className="font-mono">A {(hashA?.median ?? 0).toFixed(2)} · B {(hashB?.median ?? 0).toFixed(2)}</dd>
              </div>
              <div className="flex justify-between">
                <dt>参与比对的低频系数</dt>
                <dd className="font-mono">{LOW_FREQ}×{LOW_FREQ} = 64</dd>
              </div>
              <div className="flex justify-between">
                <dt>哈希输入分辨率</dt>
                <dd className="font-mono">{HASH_SIZE}×{HASH_SIZE} 灰度</dd>
              </div>
            </dl>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">当前场景</p>
            <ul className="mt-2 space-y-1.5 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              {scenesMeta.map((scene, index) => (
                <li key={`${scene.value}-${index}`} className="flex gap-2">
                  <span className="font-mono text-slate-400">{index === 0 ? "A" : "B"}</span>
                  <span><b className="text-slate-600 dark:text-slate-300">{scene.label}</b>：{scene.note}</span>
                </li>
              ))}
              <li className="text-slate-400">流程：灰度 → 32×32 → DCT → 取左上 8×8 → 排除 DC 取中值 → 逐系数二值化。</li>
            </ul>
          </section>

          <section className="rounded-2xl border border-amber-200 bg-amber-50/70 px-3 py-2 text-[11px] leading-relaxed text-amber-800 dark:border-amber-900/60 dark:bg-amber-900/20 dark:text-amber-200">
            教学要点：低频系数代表画面的整体结构，所以小幅平移或轻微亮度变化通常只改变少量比特；
            纯色背景会让几乎所有系数接近零，中值失去区分度，是 pHash 门控的经典反例。
            实际系统还需定时刷新参考帧，防止画面缓慢漂移后一直判为“无变化”。
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}
