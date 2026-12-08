export type SplitMode = "train" | "valid" | "test" | "evolution";

export type LibraryType = "alpha_idea" | "remediation";

export type FactorFamily =
  | "reversal"
  | "momentum"
  | "volatility"
  | "liquidity"
  | "volume_price"
  | "higher_moment"
  | "structure"
  | "risk_control";

export type DerivationType =
  | "replication"
  | "proxy_adaptation"
  | "cross_synthesis"
  | "structural_twist"
  | "first_principles";

export type DecaySymptom =
  | "OVERFIT_DROP"
  | "SIGN_FLIP"
  | "TEMPORAL_DECAY"
  | "FAST_HORIZON_DECAY"
  | "TOO_SLOW_LAG"
  | "REGIME_SENSITIVE"
  | "HIGH_VOL_CRASH"
  | "STYLE_BETA_DRIFT"
  | "INDUSTRY_CONCENTRATION"
  | "COST_EROSION"
  | "ILLIQUID_LIMIT_TRAP"
  | "OUTLIER_NONLINEAR"
  | "SHORT_SIDE_ONLY"
  | "NON_MONOTONIC"
  | "HIGH_REDUNDANCY";

export type CriticDecision = "APPROVE" | "REJECT";

export type RejectReasonCategory =
  | "none"
  | "citation_hallucination"
  | "lazy_replication"
  | "weak_proxy"
  | "param_tweaking"
  | "logic_flaw"
  | "data_unavailable";

export type AgentDecision = "ACCEPT" | "REFINE" | "ABANDON";

export type NodeStatus =
  | "PENDING"
  | "APPROVED"
  | "REJECTED"
  | "SANDBOX_FAILED"
  | "DIAGNOSED"
  | "ACCEPTED"
  | "REFINED"
  | "REVERTED"
  | "ABANDONED";

export type SynthesisMode =
  | "equal_weight"
  | "rolling_icir"
  | "lightgbm"
  | "alpha158_incremental"
  | "alpha158_baseline";

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

export interface RunManifest {
  schema_version: 1;
  exp_id: string;
  ablation_name: string;
  is_mock: boolean;
  status: "running" | "paused" | "failed" | "completed";
  budget: number;
  evaluated: number;
  last_event_id: string | null;
  resume_from_node_id: string | null;
}

export interface SourceClaim {
  chunk_id: string;
  book: string;
  page: number | null;
  summary: string;
  chapter: string | null;
}

export interface CreativeExtension {
  delta_from_source: string;
  proxy_mapping: string | null;
  economic_mechanism: string;
  formula_latex: string;
  expected_failure_modes: string[];
}

export interface RevisionExtension {
  target_symptoms: DecaySymptom[];
  structural_changes: string;
  formula_latex: string;
}

export function isRevisionExtension(
  ext: CreativeExtension | RevisionExtension,
): ext is RevisionExtension {
  return "structural_changes" in ext;
}

export interface CriticReview {
  decision: CriticDecision;
  reject_reason_category: RejectReasonCategory;
  grounding_feedback: string;
  extension_feedback: string;
  actionable_suggestions: string[];
}

export interface ASTMetrics {
  passed: boolean;
  ast_nodes: number;
  max_depth: number;
  num_constants: number;
  edit_distance: number | null;
  constant_only_change: boolean;
  ast_dist_to_source: number | null;
  violations: string[];
}

export interface DynamicCheckResult {
  passed: boolean;
  truncation_passed: boolean;
  perturbation_passed: boolean;
  sample_instruments: number;
  sample_dates: number;
  split_date: string | null;
  first_divergent_date: string | null;
  max_abs_diff: number | null;
  atol: number;
  error_message: string | null;
}

export interface HealthCheckResult {
  passed: boolean;
  index_aligned: boolean;
  is_numeric: boolean;
  coverage: number;
  min_cross_sectional_std: number;
  nan_ratio: number;
  inf_count: number;
  violations: string[];
}

export interface SandboxReport {
  passed: boolean;
  runtime_seconds: number;
  timed_out: boolean;
  error_type: string | null;
  error_message: string | null;
  traceback: string | null;
  ast_metrics: ASTMetrics | null;
  dynamic_check: DynamicCheckResult | null;
  health_check: HealthCheckResult | null;
}

export interface TemporalDecayMetrics {
  annual_ic: Record<string, number>;
  annual_rank_ic: Record<string, number>;
  rolling_60d_ic_slope: number | null;
  rolling_120d_ic_slope: number | null;
}

export interface TemporalComparisonMetrics {
  ic_retention_ratio: number | null;
  rank_ic_retention_ratio: number | null;
  sign_consistent: boolean;
}

export interface HorizonDecayMetrics {
  horizon_rank_ic: Record<string, number>;
  horizon_rank_icir: Record<string, number>;
  ar1_autocorr: number | null;
  half_life_days: number | null;
}

export interface RegimeMetrics {
  trend_rank_ic: Record<string, number>;
  trend_rank_icir: Record<string, number>;
  volatility_rank_ic: Record<string, number>;
  volatility_rank_icir: Record<string, number>;
  volume_rank_ic: Record<string, number>;
  volume_rank_icir: Record<string, number>;
}

export interface StyleAttributionMetrics {
  raw_rank_ic: number;
  resid_rank_ic: number;
  raw_rank_icir: number;
  resid_rank_icir: number;
  style_exposures: Record<string, number>;
  industry_ic_shares: Record<string, number>;
}

export interface TurnoverCostMetrics {
  top_n_daily_turnover: number;
  gross_annual_return: number | null;
  net_annual_return: number | null;
  gross_sharpe: number | null;
  net_sharpe: number | null;
  sharpe_erosion: number | null;
  tradable_rank_ic: number | null;
  limit_ic_loss: number | null;
}

export interface DistributionAsymmetryMetrics {
  ic_rank_ic_gap: number;
  skewness: number | null;
  kurtosis: number | null;
  quantile_5_monotonicity: number | null;
  quantile_10_monotonicity: number | null;
  long_excess_return: number | null;
  short_excess_return: number | null;
  long_excess_share: number | null;
  quantile_returns: Record<string, number>;
}

export interface NoveltyMetrics {
  max_pool_corr: number;
  most_similar_factor_id: string | null;
  max_corr_alpha158: number | null;
  most_similar_alpha158: string | null;
  ast_dist_to_source: number | null;
}

export interface FitnessBreakdown {
  valid_rank_icir: number;
  valid_resid_rank_icir: number;
  resid_icir_bonus: number;
  decay_penalty: number;
  turnover_penalty: number;
  complexity_penalty: number;
  correlation_penalty: number;
  total_score: number;
}

export interface GateResult {
  passed: boolean;
  sign_consistent: boolean;
  rank_ic_passed: boolean;
  rank_icir_passed: boolean;
  resid_rank_ic_passed: boolean;
  long_excess_positive: boolean;
  redundancy_passed: boolean;
  sandbox_passed: boolean;
  reasons: string[];
}

export interface SplitDiagnosisMetrics {
  ic: number;
  rank_ic: number;
  rank_icir: number;
  temporal: TemporalDecayMetrics;
  horizon: HorizonDecayMetrics;
  regime: RegimeMetrics;
  style: StyleAttributionMetrics;
  turnover_cost: TurnoverCostMetrics;
  distribution: DistributionAsymmetryMetrics;
}

export interface DiagnosisReport {
  factor_id: string | null;
  split_mode: SplitMode;
  primary_horizon: number;
  signal_sign: 1 | -1;
  sign_flipped: boolean;
  train: SplitDiagnosisMetrics;
  valid: SplitDiagnosisMetrics;
  temporal_comparison: TemporalComparisonMetrics;
  decay_symptoms: DecaySymptom[];
  novelty: NoveltyMetrics;
  fitness: FitnessBreakdown;
  gate: GateResult;
  summary: string | null;
}

export interface EvolutionNode {
  node_id: string;
  seed_id: string;
  parent_id: string | null;
  base_node_id: string | null;
  iteration: number;
  action: AgentDecision | null;
  reverted_from: string | null;
  derivation_type: DerivationType;
  source_claim: SourceClaim[];
  creative_extension: CreativeExtension | RevisionExtension;
  critic_review: CriticReview | null;
  reject_reason_category: RejectReasonCategory;
  rag_citations: string[];
  novelty_metrics: NoveltyMetrics | null;
  code: string | null;
  code_diff: string | null;
  sandbox_report: SandboxReport | null;
  diagnosis: DiagnosisReport | null;
  fitness_score: number | null;
  status: NodeStatus;
  created_at: string | null;
}

export interface TreeEdge {
  source: string;
  target: string;
}

export interface EvolutionTreeResponse {
  nodes: EvolutionNode[];
  edges: TreeEdge[];
}

export interface PeriodMetrics {
  ic: number | null;
  icir: number | null;
  rank_ic: number | null;
  rank_icir: number | null;
  quantile_5_monotonicity: number | null;
  quantile_10_monotonicity: number | null;
  long_short_annual_return: number | null;
  annual_return: number | null;
  excess_annual_return: number | null;
  information_ratio: number | null;
  sharpe: number | null;
  max_drawdown: number | null;
  excess_max_drawdown: number | null;
  calmar: number | null;
  daily_turnover: number | null;
}

export interface RobustnessMetrics {
  total_evaluated: number;
  accepted_count: number;
  acceptance_rate: number;
  rejected_count: number;
  reverted_count: number;
  abandoned_count: number;
  bh_fdr_significant_ratio: number | null;
  deflated_sharpe_ratio: number | null;
  subperiod_metrics: Record<string, PeriodMetrics>;
}

export interface DailyPoint {
  trading_date: string;
  split: "train" | "valid" | "test";
  nav: number;
  benchmark_nav: number;
  excess_return: number;
  drawdown: number;
  turnover: number;
}

export interface BacktestSummary {
  exp_id: string;
  universe: string;
  synthesis_mode: SynthesisMode;
  train: PeriodMetrics;
  valid: PeriodMetrics;
  test: PeriodMetrics | null;
  robustness: RobustnessMetrics | null;
  factor_ids: string[];
  feature_importance: Record<string, number>;
  metadata: Record<string, unknown>;
  daily: DailyPoint[];
}

export interface ChapterCoverageEntry {
  library_type: LibraryType;
  book: string;
  chapter: string;
  explored_count: number;
  accepted_count: number;
  acceptance_rate: number;
}

export interface ChapterCoverage {
  exp_id: string;
  entries: ChapterCoverageEntry[];
  updated_at: string | null;
}

export interface RoleUsage {
  role: string;
  model: string;
  requests: number;
  retries: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
}

export interface UsageSummary {
  exp_id: string;
  roles: Record<string, RoleUsage>;
  total_requests: number;
  total_retries: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_estimated_cost_usd: number;
}

export interface ExperienceEntry {
  entry_id: string;
  exp_id: string | null;
  node_id: string;
  factor_family: FactorFamily;
  decay_symptoms: DecaySymptom[];
  revision_type: string;
  derivation_type: DerivationType | null;
  delta_fitness: number;
  outcome: NodeStatus;
  lesson: string;
  created_at: string | null;
}

export interface RunPayload {
  status: "running" | "paused" | "failed" | "completed";
  budget: number;
  evaluated: number;
}

export interface NodePayload {
  status: NodeStatus;
  evaluated: number;
}

export interface GateSummary {
  passed: boolean;
  reasons: string[];
}

export interface GatePayload {
  gate: GateSummary;
}

export interface EventRecord {
  event_id: string;
  exp_id: string;
  timestamp: string;
  stage: string;
  event_type: "run_status" | "node_status" | "gate_evaluated";
  seed_id: string | null;
  node_id: string | null;
  role: string | null;
  message: string;
  payload: RunPayload | NodePayload | GatePayload;
}

export interface BacktestHighlight {
  universe: string;
  synthesis_mode: SynthesisMode;
  train_rank_ic: number | null;
  valid_rank_ic: number | null;
  test_rank_ic: number | null;
  valid_sharpe: number | null;
  test_sharpe: number | null;
  valid_annual_return: number | null;
  test_annual_return: number | null;
  valid_excess_annual_return: number | null;
  test_excess_annual_return: number | null;
  valid_max_drawdown: number | null;
  test_max_drawdown: number | null;
  valid_daily_turnover: number | null;
  test_daily_turnover: number | null;
  has_test: boolean;
}

export interface NoveltyOverview {
  count_with_alpha158_corr: number;
  mean_max_corr_alpha158: number | null;
  median_max_corr_alpha158: number | null;
  max_corr_alpha158_values: number[];
  ast_dist_to_source_values: number[];
}

export interface ExperimentOverviewResponse {
  manifest: RunManifest;
  usage: UsageSummary;
  total_nodes: number;
  accepted_count: number;
  acceptance_rate: number;
  status_counts: Record<string, number>;
  derivation_type_counts: Record<string, number>;
  derivation_accepted_counts: Record<string, number>;
  reject_reason_counts: Record<string, number>;
  symptom_counts: Record<string, number>;
  novelty: NoveltyOverview;
  backtest_highlights: BacktestHighlight[];
  chapter_count: number;
  event_count: number;
  has_events: boolean;
}

export interface DemoRunRequest {
  topic?: string;
  mode?: "auto" | "live" | "replay";
  source_exp_id?: string | null;
  max_iterations?: number;
  replay_interval_ms?: number;
}

export interface DemoRunResponse {
  task_id: string;
  mode: "live" | "replay";
  source_exp_id: string | null;
  fallback_reason: string | null;
}

export interface DemoCompletion {
  status: "completed" | "failed";
  message: string;
}

export interface ChunkExcerptItem {
  chunk_id: string;
  book: string;
  chapter: string;
  page: number | null;
  citation: string | null;
  mechanism_summary: string;
  text: string;
  has_formula: boolean;
}

export interface RagChunkResponse {
  chunk_id: string;
  available: boolean;
  book: string | null;
  chapter: string | null;
  page: number | null;
  citation: string | null;
  mechanism_summary: string | null;
  raw_text: string | null;
  has_formula: boolean;
  previous_chunks: ChunkExcerptItem[];
  next_chunks: ChunkExcerptItem[];
  unavailable_reason: string | null;
}
