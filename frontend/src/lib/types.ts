/**
 * Types mirroring the FastAPI response models in `src/api/schemas.py`.
 *
 * Kept hand-written rather than generated: the surface is small, and having the
 * contract visible in one readable file is worth more here than a build step.
 */

export type RiskLevel = "low" | "medium" | "high";
export type UncertaintyLevel = "low" | "moderate" | "high";
export type FeatureGroup = "activity" | "assessment" | "interaction" | "temporal";

export interface TemporalWindowUsage {
  scale_weeks: number;
  label: string;
  usage: number;
}

export interface Health {
  status: "ok" | "degraded";
  model_loaded: boolean;
  profile: string;
  num_students: number;
  num_weeks: number;
  min_prediction_week: number;
  decision_threshold: number;
  medium_band: number;
  high_band: number;
  uncertainty_review_threshold: number;
  mc_samples: number;
  artifacts_available: Record<string, boolean>;
  version: string;
}

export interface Prediction {
  student_id: string;
  week: number;
  risk_probability: number;
  risk_level: RiskLevel;
  confidence_score: number;
  uncertainty_std: number;
  uncertainty_level: UncertaintyLevel;
  prediction_interval_lower: number;
  prediction_interval_upper: number;
  requires_human_review: boolean;
  review_reason: string | null;
  responsible_ai_note: string;
}

export interface StudentSummary {
  student_id: string;
  week: number;
  risk_probability: number;
  risk_level: RiskLevel;
  confidence_score: number;
  uncertainty_std: number;
  requires_human_review: boolean;
  course_id: string;
  gender: string;
  age_group: string;
  academic_background: string;
  split: string;
}

export interface Cohort {
  week: number;
  total_students: number;
  average_risk: number;
  high_risk_count: number;
  medium_risk_count: number;
  low_risk_count: number;
  review_count: number;
  decision_threshold: number;
  students: StudentSummary[];
  responsible_ai_note: string;
}

export interface StudentList {
  count: number;
  returned: number;
  demo_student_ids: string[];
  student_ids: string[];
}

export interface RiskTrajectory {
  student_id: string;
  weeks: number[];
  risk_probabilities: number[];
  risk_levels: RiskLevel[];
  confidence_scores: number[];
  uncertainty_stds: number[];
  requires_human_review: boolean[];
  student_context: {
    student_id: string;
    course_id: string;
    gender: string;
    age_group: string;
    academic_background: string;
    final_dropout: number;
    split: string;
  };
  responsible_ai_note: string;
}

export interface BehavioralIndicator {
  feature: string;
  label: string;
  group: FeatureGroup;
  unit: string;
  impact_on_risk: number;
  direction: string;
  observed_value: number;
  cohort_average: number;
  observed_display: string;
  cohort_display: string;
  comparison: string;
  window: string;
  higher_is_better: boolean;
  concerning_side: boolean;
}

export interface Explanation {
  student_id: string;
  week: number;
  risk_probability: number;
  risk_level: RiskLevel;
  confidence_score: number;
  uncertainty_std: number;
  uncertainty_level: UncertaintyLevel;
  requires_human_review: boolean;
  review_reason: string | null;
  decision_threshold: number;
  top_attention_weeks: { week: number; attention_weight: number }[];
  attention_is_concentrated: boolean;
  attention_spread: number;
  attention_weights: { week: number; weight: number }[];
  temporal_window_usage: TemporalWindowUsage[];
  top_behavioral_indicators: BehavioralIndicator[];
  protective_indicators: BehavioralIndicator[];
  natural_language_explanation: string;
  recommended_actions: string[];
  method_note: string;
  responsible_ai_note: string;
}

export interface ClassificationMetrics {
  n: number;
  week?: number;
  threshold: number;
  positive_rate: number;
  base_rate: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  f2_score: number;
  auc_roc: number;
  average_precision: number;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
  true_negatives: number;
}

export interface ConfidenceInterval {
  point: number;
  lower: number;
  upper: number;
}

export interface TimelineFeature {
  feature: string;
  label: string;
  group: FeatureGroup;
  unit: string;
  derived: boolean;
  higher_is_better: boolean;
  weekly_values: number[];
  cohort_weekly_average: number[];
}

export interface StudentTimeline {
  student_id: string;
  weeks: number[];
  features: TimelineFeature[];
  context: Record<string, string | number>;
}

export interface BaselineResult {
  family: "classical" | "deep" | "ablation" | "proposed";
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  auc_roc: number;
  early_week: number;
  early_week_auc: number;
  early_week_f1: number;
  final_week_auc: number;
  parameters: number | null;
  train_seconds: number;
}

export interface BaselineComparison {
  profile: string;
  note: string;
  test_students: number;
  prediction_weeks: [number, number];
  results: Record<string, BaselineResult>;
  summary: {
    ranking_by_auc: string[];
    best_non_hatf: string;
    hatf_auc_gain_over_best_baseline: number;
    hatf_f1_gain_over_best_baseline: number;
    adaptive_window_auc_gain: number;
    adaptive_window_early_week_auc_gain: number;
    week_embedding_early_week_auc_gain: number;
  };
}

export interface Metrics {
  baselines: BaselineComparison | null;
  overall: {
    profile: string;
    split: string;
    note: string;
    decision_threshold: number;
    pooled_all_weeks: ClassificationMetrics;
    "pooled_all_weeks_at_0.5": ClassificationMetrics;
    confidence_intervals_95: Record<string, ConfidenceInterval>;
    confidence_interval_note: string;
    final_week: ClassificationMetrics;
    earliest_week_reaching_f1_target: number | null;
    f1_target_used: number;
  };
  weekwise: {
    decision_threshold: number;
    min_prediction_week: number;
    note: string;
    weeks: Record<string, ClassificationMetrics>;
  };
  uncertainty: {
    mc_samples: number;
    mean_confidence: number;
    mean_uncertainty_std: number;
    median_uncertainty_std: number;
    max_uncertainty_std: number;
    uncertainty_review_threshold: number;
    borderline_review_band: number;
    share_flagged_for_review: number;
    share_flagged_high_uncertainty: number;
    share_flagged_borderline: number;
    expected_calibration_error: number;
    confidence_buckets: {
      bucket: string;
      count: number;
      mean_confidence: number;
      observed_accuracy: number;
    }[];
    uncertainty_by_outcome: { dropout: number; retained: number };
  };
  training: {
    trained_at: string;
    training_seconds: number;
    epochs_run: number;
    best_epoch: number;
    best_val_auc_roc: number;
    decision_threshold: number;
    decision_threshold_source: string;
    num_parameters: number;
    fairness_lambda: number;
    input_noise_std: number;
    calibration: {
      method: string;
      slope: number;
      intercept: number;
      validation_ece_before: number;
      validation_ece_after: number;
      note: string;
    };
    architecture: Record<string, unknown>;
    dataset: {
      num_students: number;
      num_weeks: number;
      num_features: number;
      splits: Record<string, { count: number; dropout_rate: number }>;
    };
    history: {
      epoch: number;
      train_loss: number;
      val_auc_roc: number;
      learning_rate: number;
    }[];
  };
}

export interface GroupMetrics {
  n: number;
  reliable: boolean;
  base_rate: number;
  positive_prediction_rate: number;
  true_positive_rate: number;
  false_positive_rate: number;
  precision: number;
  recall: number;
  f1_score: number;
  accuracy: number;
}

export interface AttributeReport {
  groups: Record<string, GroupMetrics>;
  n_groups: number;
  n_reliable_groups: number;
  gaps_computed_over: string;
  demographic_parity_difference: number;
  demographic_parity_ratio: number;
  equalized_odds_tpr_difference: number;
  equalized_odds_fpr_difference: number;
  equalized_odds_difference: number;
  equalized_odds_tpr_ratio: number;
  equalized_odds_fpr_ratio: number;
  equalized_odds_ratio: number;
}

export interface IndividualFairness {
  consistency: number;
  mean_neighbour_deviation: number;
  k: number;
  counterfactual: {
    max_prediction_change: number;
    mean_prediction_change: number;
    satisfied: boolean;
    note: string;
  };
}

export interface FairnessReport {
  decision_threshold: number;
  min_group_size: number;
  n_evaluated: number;
  overall_positive_prediction_rate: number;
  overall_base_rate: number;
  attributes: Record<string, AttributeReport>;
  individual_fairness: IndividualFairness;
  summary: {
    worst_demographic_parity_difference: number;
    worst_equalized_odds_difference: number;
    worst_equalized_odds_ratio: number;
    attribute_with_largest_parity_gap: string | null;
  };
  interpretation_note: string;
  context: Record<string, unknown>;
}

export interface ModelCard {
  model_name: string;
  version: string;
  profile: string;
  task: string;
  research_connection: {
    paper_title: string;
    status: string;
    author_note: string;
    poc_relationship: string;
  };
  intended_use: { primary: string; users: string[]; human_in_the_loop: boolean };
  out_of_scope_use: string[];
  training_data: {
    source: string;
    students: number;
    weeks: number;
    features: number;
    contains_personal_data: boolean;
    splits: Record<string, { count: number; dropout_rate: number }>;
  };
  architecture: {
    name: string;
    num_parameters: number;
    num_features: number;
    conv_kernel_sizes: number[];
    conv_padding: string;
    hidden_size: number;
    lstm_layers: number;
    lstm_direction: string;
    attention_heads: number;
    dropout_rate: number;
    prediction_week_embedding: boolean;
    static_features_used: string[];
    sensitive_attributes_in_model: boolean;
  };
  performance_summary: Record<string, number | number[] | null>;
  uncertainty_summary: Record<string, number | string>;
  fairness_summary: Record<string, number | string | string[] | boolean | null>;
  limitations: string[];
  responsible_ai_note: string;
}
