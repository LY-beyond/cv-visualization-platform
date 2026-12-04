import React from "react";
import ReactDOM from "react-dom/client";

import App from "./App";
import "katex/dist/katex.min.css";
import "./index.css";
import { installRangeProgress } from "./lib/rangeProgress";

// 让所有原生 range 滑块的蓝色已填充段跟随实际取值（CSS 变量缺省只有 30%）
installRangeProgress();

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
