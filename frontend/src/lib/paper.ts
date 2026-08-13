/**
 * Publication metadata for the research paper this project implements.
 *
 * Single source of truth for anything about the paper itself. Figures here are
 * the PAPER'S results on real LMS data — they are NOT this project's results and
 * must always be labelled as such wherever they appear.
 *
 * Author e-mail addresses appear on the paper but are deliberately omitted here:
 * this is a public portfolio site and republishing five other people's contact
 * details serves no purpose.
 */

export const PAPER = {
  title:
    "Hybrid Attention-Based Temporal Modeling for Early Dropout Prediction in Learning Management Systems",

  // Every entry carries the same fields so the union stays uniform under
  // `as const` — otherwise `isMe` is unreachable on the entries that lack it.
  authors: [
    { name: "Pradeep Jha", order: 1, isMe: false, presented: false },
    { name: "Manju Mathur", order: 2, isMe: false, presented: false },
    { name: "Abhay Purohit", order: 3, isMe: false, presented: false },
    { name: "Milan Soni", order: 4, isMe: true, presented: false },
    { name: "Avadhi Singhal", order: 5, isMe: false, presented: true },
    { name: "Abhilash Joshi", order: 6, isMe: false, presented: false },
  ],

  affiliation: "Department of Computer Science & Engineering, Global Institute of Technology",
  affiliationLocation: "Jaipur, Rajasthan, India",

  venue: {
    name: "8th Parul University International Conference on Engineering & Technology",
    shortName: "PiCET-2026",
    theme: "Innovations in Computing: Smart, Sustainable and Emerging Technologies",
    organiser: "Faculty of Engineering & Technology, Parul University",
    dates: "1–2 May 2026",
    paperId: "PU/PiCET26/COP/327",
  },

  publication: {
    proceedings: "IET Conference Proceedings",
    indexing: "Scopus indexed",
    status: "Presented at PiCET-2026; in press with IET Conference Proceedings",
    /** Set this when the DOI / proceedings link goes live. */
    url: null as string | null,
  },

  keywords: [
    "Dropout prediction",
    "Attention mechanisms",
    "Temporal modeling",
    "Learning management systems",
    "Educational data mining",
    "Early intervention",
  ],

  abstractPlain: [
    "Online and blended courses lose a large share of their students, and the warning signs move week to week — but most prediction models treat engagement as static and miss those changes.",
    "The paper proposes the Hybrid Attention Temporal Framework (HATF): multi-scale temporal modelling to catch both sudden and slow behavioural change, attention to identify which periods mattered, adaptive time windows instead of one fixed window for every course, Bayesian uncertainty estimation so predictions come with a confidence measure, and fairness-aware training across student groups.",
    "It was evaluated on three real LMS datasets. The attention maps also gave educators a readable account of which learning periods drive dropout risk.",
  ],

  /** The paper's own results on real data. Never mix these with the POC's. */
  reportedResults: {
    datasets: [
      { label: "Computer science", students: 2847, courses: 15 },
      { label: "Business administration", students: 1932, courses: 12 },
      { label: "Engineering", students: 3156, courses: 18 },
    ],
    totalStudents: 7935,
    totalCourses: 45,

    headline: { accuracy: 92.4, precision: 91.2, f1: 94.2, auc: 96.1 },

    /** Table 2 — HATF against the baselines the paper compares with. */
    baselineTable: [
      { model: "Logistic Regression", accuracy: 78.3, precision: 76.1, f1: 77.6, auc: 82.4 },
      { model: "Random Forest", accuracy: 82.7, precision: 80.9, f1: 82.3, auc: 87.1 },
      { model: "LSTM", accuracy: 85.9, precision: 84.2, f1: 85.4, auc: 89.8 },
      { model: "Attention–CNN", accuracy: 87.3, precision: 86.1, f1: 87.1, auc: 91.2 },
      { model: "FWTS–CNN", accuracy: 89.1, precision: 87.8, f1: 88.8, auc: 92.5 },
      { model: "HATF (proposed)", accuracy: 92.4, precision: 91.2, f1: 94.2, auc: 96.1, isProposed: true },
    ],

    /** Figure 2 — week-wise early prediction. */
    weekwise: [
      { week: "2", f1: 78.9, auc: 83.2 },
      { week: "3", f1: 86.4, auc: 89.7 },
      { week: "4", f1: 91.2, auc: 93.8 },
      { week: "5+", f1: 94.2, auc: 96.1 },
    ],

    /** Table 3 — fairness across demographic groups. */
    fairness: [
      { group: "Gender", parityDifference: "< 0.05", equalisedOddsRatio: 0.97 },
      { group: "Age group", parityDifference: "< 0.06", equalisedOddsRatio: 0.96 },
      { group: "Academic background", parityDifference: "< 0.07", equalisedOddsRatio: 0.95 },
    ],

    uncertainty: {
      calibrationError: 0.034,
      highConfidenceAccuracy: 87,
      lowConfidenceAccuracy: 73,
      mcSamples: 100,
    },

    /**
     * The paper's abstract states F1 94.1 / AUC 96.9, while Table 2, the
     * Discussion and the Conclusion all state F1 94.2 / AUC 96.1. This site uses
     * the Table 2 figures (the majority and the ones tied to the results table)
     * and notes the discrepancy rather than silently picking one.
     */
    abstractDiscrepancy: {
      abstract: { f1: 94.1, auc: 96.9 },
      table: { f1: 94.2, auc: 96.1 },
    },
  },

  /** How each part of the paper is realised in this codebase. */
  implementationMap: [
    {
      component: "Multi-scale temporal encoder",
      paper: "Conv1D with kernel sizes {1, 3, 7}, feeding an LSTM",
      here: "Implemented exactly, with causal (left-only) padding added so a truncated week can never see the future",
      status: "faithful",
    },
    {
      component: "Adaptive time windows",
      paper: "Flexible, information-driven windows instead of one fixed size",
      here: "A learned softmax gate over the kernel scales, computed per student and per week, surfaced in the UI",
      status: "interpreted",
    },
    {
      component: "Multi-head attention",
      paper: "8 heads over the LSTM output; context vector = attention × output",
      here: "Implemented exactly; the prediction head reads the context vector directly, as in the paper",
      status: "faithful",
    },
    {
      component: "Bayesian prediction layer",
      paper: "Monte Carlo Dropout, 100 samples, for uncertainty",
      here: "100 samples on the full profile (30 on the fast demo profile), plus Platt calibration",
      status: "faithful",
    },
    {
      component: "Feature families",
      paper: "Activity, Assessment, Interaction, Temporal",
      here: "All four, 25 engineered features",
      status: "faithful",
    },
    {
      component: "Fairness-aware training",
      paper: "Demographic parity, equalised odds, individual fairness as loss constraints",
      here: "All three measured; demographic parity added as an in-batch training penalty",
      status: "partial",
    },
    {
      component: "Early prediction from week 2",
      paper: "P(dropout | X₁:t), minimum t = 2",
      here: "One model serves every week from 2 onward, trained on truncated sequences",
      status: "faithful",
    },
    {
      component: "Baseline comparison",
      paper: "LR, RF, SVM, LSTM, CNN, CNN-LSTM, Transformer, Attention-CNN, FWTS-CNN, Time-Aware Rules",
      here: "8 of the 10 reproduced under identical conditions; FWTS-CNN and Time-Aware Rules omitted as they need their source papers' specifics",
      status: "partial",
    },
  ],
} as const;

export type PaperAuthor = (typeof PAPER.authors)[number];
