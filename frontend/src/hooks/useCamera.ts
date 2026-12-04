import { useCallback, useEffect, useRef, useState } from "react";

/**
 * 摄像头采集的共享控制器。
 *
 * 统一处理三件容易出错的事，避免每个案例各写一遍：
 * - 安全上下文检查（非 https/localhost 时直接给出可读提示，而不是抛异常）；
 * - 采集失败分类（权限被拒绝、找不到设备、被其他程序占用）；
 * - 释放：关闭、切换输入源、组件卸载时都停止所有 track 并解绑 srcObject。
 *
 * 画面只在浏览器内存中流转，不经过网络。
 */

export type CameraStatus = "idle" | "starting" | "live" | "error";

export interface CameraController {
  videoRef: React.MutableRefObject<HTMLVideoElement | null>;
  status: CameraStatus;
  message: string | null;
  start: () => Promise<void>;
  stop: () => void;
}

const DEFAULT_WIDTH = 640;
const DEFAULT_HEIGHT = 480;

function describeError(error: unknown): string {
  if (typeof DOMException !== "undefined" && error instanceof DOMException) {
    if (error.name === "NotAllowedError") return "摄像头权限被拒绝，请在浏览器地址栏重新允许后重试。";
    if (error.name === "NotFoundError") return "未检测到可用摄像头设备。";
    if (error.name === "NotReadableError") return "摄像头被其他程序占用，请关闭占用后重试。";
    if (error.name === "OverconstrainedError") return "摄像头不支持请求的分辨率，已回退为默认参数。";
  }
  return error instanceof Error ? error.message : "无法打开摄像头。";
}

export function useCamera(options?: { width?: number; height?: number }): CameraController {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const attemptRef = useRef(0);
  const [status, setStatus] = useState<CameraStatus>("idle");
  const [message, setMessage] = useState<string | null>(null);
  const width = options?.width ?? DEFAULT_WIDTH;
  const height = options?.height ?? DEFAULT_HEIGHT;

  const stop = useCallback(() => {
    attemptRef.current += 1;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    const video = videoRef.current;
    if (video) {
      video.srcObject = null;
      video.onloadedmetadata = null;
    }
    setStatus("idle");
  }, []);

  const start = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setStatus("error");
      setMessage(
        typeof window !== "undefined" && !window.isSecureContext
          ? "浏览器只在 HTTPS 或 localhost 下允许摄像头，当前页面不是安全上下文。"
          : "当前浏览器不支持摄像头，请改用示例或上传文件。",
      );
      return;
    }
    const video = videoRef.current;
    if (!video) {
      setStatus("error");
      setMessage("视频元素尚未挂载，请稍后重试。");
      return;
    }
    const attempt = attemptRef.current + 1;
    attemptRef.current = attempt;
    setStatus("starting");
    setMessage(null);
    // 部分环境（无设备、权限弹窗被挂起）会让 getUserMedia 长时间不返回，加超时兜底
    let timeoutId: number | undefined;
    const timeout = new Promise<never>((_, reject) => {
      timeoutId = window.setTimeout(() => reject(new Error("timeout")), 10000);
    });
    try {
      const stream = await Promise.race([
        navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: width }, height: { ideal: height } },
          audio: false,
        }),
        timeout,
      ]);
      if (attempt !== attemptRef.current) {
        // 已超时或已关闭：丢弃这次迟到的流，避免摄像头一直亮着
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();
      setStatus("live");
    } catch (error) {
      if (attempt !== attemptRef.current) return;
      stop();
      setStatus("error");
      setMessage(
        error instanceof Error && error.message === "timeout"
          ? "打开摄像头超时：设备可能被占用或浏览器未响应，请重试；也可改用示例或上传文件。"
          : describeError(error),
      );
    } finally {
      if (timeoutId !== undefined) window.clearTimeout(timeoutId);
    }
  }, [height, stop, width]);

  useEffect(() => stop, [stop]);

  return { videoRef, status, message, start, stop };
}
