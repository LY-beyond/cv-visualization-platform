import { lazy, type ComponentType } from "react";

import type { CaseMeta } from "../api/types";

const ConvSlide = lazy(() => import("./frontend/ConvSlideCase"));
const PoolingDemo = lazy(() => import("./frontend/BasicCases").then((module) => ({ default: module.PoolingDemo })));
const BowAnimation = lazy(() => import("./frontend/ClassificationCases").then((module) => ({ default: module.BowAnimation })));
const CnnStructure = lazy(() => import("./frontend/ClassificationCases").then((module) => ({ default: module.CnnStructure })));
const TrainingCurveReplay = lazy(() => import("./frontend/ClassificationCases").then((module) => ({ default: module.TrainingCurveReplay })));
const BoxFormatDemo = lazy(() => import("./frontend/DetectionCases").then((module) => ({ default: module.BoxFormatDemo })));
const IouCalculator = lazy(() => import("./frontend/DetectionCases").then((module) => ({ default: module.IouCalculator })));
const NmsSteps = lazy(() => import("./frontend/DetectionCases").then((module) => ({ default: module.NmsSteps })));
const TwoStageFlow = lazy(() => import("./frontend/DetectionCases").then((module) => ({ default: module.TwoStageFlow })));
const YoloGrid = lazy(() => import("./frontend/DetectionCases").then((module) => ({ default: module.YoloGrid })));
const ApplicationGallery = lazy(() => import("./frontend/OverviewCases").then((module) => ({ default: module.ApplicationGallery })));
const MethodCompare = lazy(() => import("./frontend/OverviewCases").then((module) => ({ default: module.MethodCompare })));
const Timeline = lazy(() => import("./frontend/OverviewCases").then((module) => ({ default: module.Timeline })));
const BiometricCompare = lazy(() => import("./frontend/RecognitionCases").then((module) => ({ default: module.BiometricCompare })));
const DistanceMatch = lazy(() => import("./frontend/RecognitionCases").then((module) => ({ default: module.DistanceMatch })));
const RecognitionModes = lazy(() => import("./frontend/RecognitionCases").then((module) => ({ default: module.RecognitionModes })));
const OnnxDetectCase = lazy(() => import("./frontend/OnnxCases").then((module) => ({ default: module.OnnxDetectCase })));
const OnnxSegmentCase = lazy(() => import("./frontend/OnnxCases").then((module) => ({ default: module.OnnxSegmentCase })));
const BowExplorer = lazy(() => import("./frontend/LabCases").then((module) => ({ default: module.BowExplorer })));
const LetterboxLab = lazy(() => import("./frontend/LabCases").then((module) => ({ default: module.LetterboxLab })));
const NmsThresholdLab = lazy(() => import("./frontend/LabCases").then((module) => ({ default: module.NmsThresholdLab })));
const SlicIterationCase = lazy(() => import("./frontend/LabCases").then((module) => ({ default: module.SlicIterationCase })));
const YoloDecodeLab = lazy(() => import("./frontend/LabCases").then((module) => ({ default: module.YoloDecodeLab })));
const SegStructure = lazy(() => import("./frontend/SegCases"));
const LenetCase = lazy(() => import("./frontend/LenetCase"));
const SegformerLab = lazy(() => import("./frontend/SegformerLab"));
const YoloLab = lazy(() => import("./frontend/YoloLab"));
const SamLab = lazy(() => import("./frontend/SamLab"));
const ClipLab = lazy(() => import("./frontend/ClipLab"));
const GanLab = lazy(() => import("./frontend/GanLab"));
const PoseLab = lazy(() => import("./frontend/PoseLab"));
const InstanceSegLab = lazy(() => import("./frontend/InstanceSegLab"));
const VlmLab = lazy(() => import("./frontend/VlmLab"));
const DiffusionLab = lazy(() => import("./frontend/DiffusionLab"));
const FlowConstraintLab = lazy(() => import("./frontend/FlowConstraintLab"));
const CameraModelLab = lazy(() => import("./frontend/CameraModelLab"));
const ProjectionMatrixLab = lazy(() => import("./frontend/ProjectionMatrixLab"));
const VitLab = lazy(() => import("./frontend/VitLab"));
const DinoLab = lazy(() => import("./frontend/DinoLab"));
const ClassificationOnnxLab = lazy(() => import("./frontend/ClassificationOnnxLab"));
const CnnLearningLab = lazy(() => import("./frontend/CnnLearningLab"));
const PixelZoomLab = lazy(() => import("./frontend/PixelZoomLab"));
const MultimodalFusionLab = lazy(() => import("./frontend/MultimodalFusionLab"));
const Segmentation3DLab = lazy(() => import("./frontend/Segmentation3DLab"));
const ConvGradientLab = lazy(() => import("./frontend/ConvGradientLab"));
const CornerLab = lazy(() => import("./frontend/CornerLab"));
const EdgeLab = lazy(() => import("./frontend/EdgeLab"));
const GeometryLab = lazy(() => import("./frontend/GeometryLab"));
const OpticalFlowLab = lazy(() => import("./frontend/OpticalFlowLab"));
const FeatureLab = lazy(() => import("./frontend/FeatureLab"));
const ClassicVisionLab = lazy(() => import("./frontend/ClassicVisionLab"));
const StereoLab = lazy(() => import("./frontend/StereoLab"));
const FrequencyLab = lazy(() => import("./frontend/FrequencyLab"));
const PhashLab = lazy(() => import("./frontend/hash/PhashLab"));
const LiveDetectLab = lazy(() => import("./frontend/live/LiveDetectLab"));
const TemporalLocalizationLab = lazy(() => import("./frontend/ActionCases").then((module) => ({ default: module.TemporalLocalizationLab })));
const Conv3dReceptiveLab = lazy(() => import("./frontend/ActionCases").then((module) => ({ default: module.Conv3dReceptiveLab })));
const StipBowLab = lazy(() => import("./frontend/StipBowLab"));
const ActionLab7Panel = lazy(() => import("./frontend/ActionLab7Panel"));
const SotMetricLab = lazy(() => import("./frontend/TrackingCases").then((module) => ({ default: module.SotMetricLab })));
const DepthSensorLab = lazy(() => import("./frontend/DepthSensorLab").then((module) => ({ default: module.DepthSensorLab })));
const RestorationLab = lazy(() => import("./frontend/RestorationLab"));
const PoseHeatmapLab = lazy(() => import("./frontend/PoseHeatmapLab"));
const VaeLab = lazy(() => import("./frontend/VaeLab"));
const TraditionalDetectLab = lazy(() => import("./frontend/DetectionLabs").then((module) => ({ default: module.TraditionalDetectLab })));
const DetrMatchLab = lazy(() => import("./frontend/DetectionLabs").then((module) => ({ default: module.DetrMatchLab })));
const AnomalyDetectLab = lazy(() => import("./frontend/DetectionLabs").then((module) => ({ default: module.AnomalyDetectLab })));
const MeanShiftLab = lazy(() => import("./frontend/TrackingCases").then((module) => ({ default: module.MeanShiftLab })));
const SiamKcfLab = lazy(() => import("./frontend/TrackingCases").then((module) => ({ default: module.SiamKcfLab })));
const MotAssocLab = lazy(() => import("./frontend/TrackingCases").then((module) => ({ default: module.MotAssocLab })));

export type CaseComponent = ComponentType<{ meta: CaseMeta }>;

/**
 * 前端交互案例注册表。
 * 新增纯前端案例时，在此登记案例标识与组件，章节页会自动挂载。
 */
const registry: Record<string, CaseComponent> = {
  timeline: Timeline,
  method_compare: MethodCompare,
  application_gallery: ApplicationGallery,
  bow_animation: BowAnimation,
  training_curve: TrainingCurveReplay,
  cnn_structure: CnnStructure,
  cnn_learning: CnnLearningLab,
  conv_gradient_lab: ConvGradientLab,
  pooling_demo: PoolingDemo,
  conv_slide: ConvSlide,
  seg_structure: SegStructure,
  kmeans_seg: Segmentation3DLab,
  graph_cut: Segmentation3DLab,
  watershed: Segmentation3DLab,
  // —— 前端实时交互实验室（升级原 backend/hybrid 案例）——
  harris_corners: CornerLab,
  fast_corners: CornerLab,
  sift_demo: CornerLab,
  canny_steps: EdgeLab,
  "lab4-canny-steps": EdgeLab,
  "lab2-edge-operators": EdgeLab,
  epipolar_geometry: GeometryLab,
  triangulation: GeometryLab,
  optical_flow_lk: OpticalFlowLab,
  feature_matching: FeatureLab,
  ransac_filter: FeatureLab,
  stitch_preview: FeatureLab,
  hough_transform: ClassicVisionLab,
  morphology_ops: ClassicVisionLab,
  frequency_lab: FrequencyLab,
  perceptual_hash: PhashLab,
  realtime_detect: LiveDetectLab,
  temporal_action_localization: TemporalLocalizationLab,
  conv3d_receptive: Conv3dReceptiveLab,
  stip_bow_lab: StipBowLab,
  action_lab7_panel: ActionLab7Panel,
  sot_metric_lab: SotMetricLab,
  depth_sensor_lab: DepthSensorLab,
  restoration_lab: RestorationLab,
  pose_heatmap_lab: PoseHeatmapLab,
  vae_latent_lab: VaeLab,
  traditional_detect_lab: TraditionalDetectLab,
  detr_match_lab: DetrMatchLab,
  anomaly_detect_lab: AnomalyDetectLab,
  meanshift_lab: MeanShiftLab,
  siam_kcf_lab: SiamKcfLab,
  mot_assoc_lab: MotAssocLab,
  block_matching: StereoLab,
  box_format: BoxFormatDemo,
  iou_calc: IouCalculator,
  nms_steps: NmsSteps,
  yolo_grid: YoloGrid,
  two_stage_flow: TwoStageFlow,
  recognition_modes: RecognitionModes,
  biometric_compare: BiometricCompare,
  distance_match: DistanceMatch,
  onnx_detect: OnnxDetectCase,
  onnx_segment: OnnxSegmentCase,
  segformer_infer: SegformerLab,
  yolo_infer: YoloLab,
  sam_prompt: SamLab,
  instance_seg: InstanceSegLab,
  vlm_lab: VlmLab,
  diffusion_lab: DiffusionLab,
  flow_constraint: FlowConstraintLab,
  camera_model: CameraModelLab,
  projection_matrix: ProjectionMatrixLab,
  vit_lab: VitLab,
  dino_lab: DinoLab,
  classification_onnx: ClassificationOnnxLab,
  pixel_zoom: PixelZoomLab,
  multimodal_fusion: MultimodalFusionLab,
  clip_alignment: ClipLab,
  pose_lab: PoseLab,
  gan_lab: GanLab,
  "lab3-bow-explorer": BowExplorer,
  "lab3-lenet-draw": LenetCase,
  "lab4-slic-player": SlicIterationCase,
  "lab5-yolo-decode": YoloDecodeLab,
  "lab5-letterbox": LetterboxLab,
  "lab5-nms-lab": NmsThresholdLab,
};

export function getCaseComponent(caseId: string): CaseComponent | undefined {
  return registry[caseId];
}
