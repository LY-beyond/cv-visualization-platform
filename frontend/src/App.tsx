import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";

const ChapterCaseStep = lazy(() => import("./components/chapters/ChapterCaseStep"));
const ChapterConceptStep = lazy(() => import("./components/chapters/ChapterConceptStep"));
const ChapterLabStep = lazy(() => import("./components/chapters/ChapterLabStep"));
const ChapterMechanismStep = lazy(() => import("./components/chapters/ChapterMechanismStep"));
const ChapterTrainStep = lazy(() => import("./components/chapters/ChapterTrainStep"));
const ChapterHomePage = lazy(() => import("./components/chapters/ChapterHomePage"));
const ModuleShell = lazy(() => import("./components/chapters/ModuleShell"));
const HomePage = lazy(() => import("./components/HomePage"));
const NotFoundPage = lazy(() => import("./pages/NotFoundPage"));
const GraphView = lazy(() => import("./pages/GraphView"));
const LearningPathPage = lazy(() => import("./pages/LearningPathPage"));
const LabsPage = lazy(() => import("./pages/LabsPage"));
const LabDetailPage = lazy(() => import("./pages/LabDetailPage"));

export default function App() {
  // 生产构建部署在 /app 下，路由需要同步 basename
  const basename = import.meta.env.BASE_URL.replace(/\/$/, "");
  return (
    <BrowserRouter
      basename={basename}
      future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
    >
      <Suspense fallback={<p role="status" className="p-8 text-center text-sm text-slate-500">正在加载页面…</p>}>
        <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<HomePage />} />
          <Route path="/path" element={<LearningPathPage />} />
          <Route path="/graph" element={<GraphView />} />
          <Route path="/labs" element={<LabsPage />} />
          <Route path="/labs/:labId" element={<LabDetailPage />} />
          <Route path="/chapters/:chapterId" element={<ModuleShell />}>
            <Route index element={<ChapterHomePage />} />
            <Route path="concept" element={<ChapterConceptStep />} />
            <Route path="mechanism" element={<ChapterMechanismStep />} />
            <Route path="lab" element={<ChapterLabStep />} />
            <Route path="case/:caseId" element={<ChapterCaseStep />} />
            <Route path="train" element={<ChapterTrainStep />} />
          </Route>
          <Route path="*" element={<NotFoundPage />} />
        </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}
