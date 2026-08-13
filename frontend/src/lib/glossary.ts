/**
 * Plain-English definitions for every number and term the dashboard shows.
 *
 * This is the single source of truth for explanations. Nothing in the UI should
 * print a number, a label or a piece of jargon that doesn't have an entry here —
 * if you add a metric, add its explanation in the same commit.
 *
 * Each entry answers the same four questions, deliberately in this order:
 *   plain  — what is it, in one sentence a non-technical person understands
 *   how    — how is it worked out
 *   means  — what does it tell you here, specifically
 *   why    — why is it worth having at all
 */

export interface GlossaryEntry {
  term: string;
  plain: string;
  how: string;
  means: string;
  why: string;
  /** What a good value looks like, where "good" is meaningful. */
  good?: string;
}

export const GLOSSARY = {
  /* ------------------------------------------------------------------ */
  /* About one student                                                   */
  /* ------------------------------------------------------------------ */

  riskScore: {
    term: "Risk score",
    plain:
      "Out of 100 students who behaved like this one, roughly this many did not finish the course.",
    how: "The model reads the student's weeks so far and produces a number, which is then corrected (“calibrated”) so the percentage means what it says.",
    means:
      "A description of a pattern, not a judgement about a person. A high score means this student's behaviour resembles students who struggled.",
    why: "It gives a teacher a place to start when they have 500 students and time to contact ten.",
  },

  riskBand: {
    term: "Risk band",
    plain: "A traffic light — low, medium or high — so nobody has to read percentages.",
    how: "“Medium” starts at the exact point where the system would flag someone. “High” is a good margin past that point.",
    means:
      "Low = looks like the rest of the cohort. Medium = the system would flag them. High = flagged with room to spare.",
    why: "Bands track the flag point automatically, so they can't drift out of step with the actual decision.",
  },

  confidence: {
    term: "Confidence",
    plain: "How much the model agrees with itself.",
    how: "The model is run 30 times with small random changes switched on. If all 30 runs land close together, confidence is high; if they scatter, it's low.",
    means:
      "High confidence means the score is stable. Low confidence means the model is genuinely unsure about this particular student.",
    why: "A score with no confidence attached invites more trust than it deserves.",
    good: "Higher is steadier — but low confidence is honesty, not failure.",
  },

  uncertainty: {
    term: "Uncertainty",
    plain: "The plus-or-minus on the risk score, like the margin of error on a poll.",
    how: "How spread out those 30 runs were.",
    means: "±0.05 means the 30 runs mostly landed within 5 percentage points of each other.",
    why: "It's what turns 'the model is unsure' into something you can act on.",
    good: "Smaller is steadier.",
  },

  humanReview: {
    term: "Needs human review",
    plain: "The system saying: don't act on me alone for this student.",
    how: "Triggered when the 30 runs disagree too much, or when the score sits right on the borderline where a nudge either way would flip the decision.",
    means: "A prompt to look at the student's situation yourself, not a conclusion.",
    why: "A system that never admits doubt gets trusted in exactly the cases where it shouldn't be.",
  },

  /* ------------------------------------------------------------------ */
  /* Why a student got their score                                       */
  /* ------------------------------------------------------------------ */

  behaviouralSignal: {
    term: "Behavioural signal",
    plain: "One thing the model watched — logins, assignments handed in, forum posts — and how much it moved this student's score.",
    how: "Take that one signal, replace it with the cohort average, run the model again, and measure how far the score moves. A big drop means the signal was doing a lot of work.",
    means:
      "“Assignments submitted, +8%” means: if this student had been average on assignments, their risk would be 8 points lower.",
    why: "It turns a score into something a teacher can check for themselves and disagree with.",
  },

  attention: {
    term: "Which weeks mattered",
    plain: "How much the model leaned on each individual week when judging this student.",
    how: "Read directly out of the model's attention layer — this is the model reporting on itself, not a guess about it.",
    means: "A tall bar on week 4 means the model's opinion rests heavily on what happened in week 4.",
    why: "It points a teacher at when things changed, not just that they did.",
  },

  timeWindow: {
    term: "How far back the model looked",
    plain:
      "Whether this student was judged on recent week-to-week swings or on a long, slow trend.",
    how: "The model learns to make this choice itself, separately for each student and each week, rather than being told a fixed window.",
    means:
      "A high '1-week' share means recent changes dominated. A high '7-week' share means the slow trend mattered more.",
    why: "Students don't all move at the same pace, so a single fixed window fits nobody well.",
  },

  /* ------------------------------------------------------------------ */
  /* Whether to trust the system at all                                  */
  /* ------------------------------------------------------------------ */

  rocAuc: {
    term: "ROC-AUC",
    plain:
      "Show it one student who dropped out and one who didn't. How often does it correctly rank the dropout as the riskier of the two?",
    how: "Compare every possible pairing of a dropout and a non-dropout, and count how often the ranking is right.",
    means: "0.84 means it gets that pairing right 84% of the time.",
    why: "It measures whether the ranking is useful, without depending on where you draw the flag line.",
    good: "0.5 is a coin flip. 1.0 is perfect. Above 0.8 is genuinely useful.",
  },

  precision: {
    term: "Precision",
    plain: "Of the students it flagged, how many really did drop out.",
    how: "Correct flags divided by total flags.",
    means: "0.60 means 6 in every 10 flagged students really were at risk — the other 4 got an unnecessary check-in.",
    why: "It tells you how much of a teacher's time the system wastes.",
  },

  recall: {
    term: "Recall",
    plain: "Of the students who really dropped out, how many the system managed to catch.",
    how: "Correct flags divided by the number of students who actually dropped out.",
    means: "0.82 means it caught roughly 8 in every 10 students who needed help, and missed 2.",
    why: "This is the number that matters most here — a missed student is a real harm.",
  },

  f1: {
    term: "F1",
    plain: "One number that balances precision and recall, so two models can be compared fairly.",
    how: "A particular kind of average of precision and recall that punishes being very bad at either.",
    means: "Useful for comparing models. Less useful on its own.",
    why: "Precision and recall can always be traded against each other; F1 stops you gaming one by ruining the other.",
  },

  tradeOff: {
    term: "Why precision is lower than recall",
    plain:
      "We chose on purpose to catch more struggling students, accepting more false alarms.",
    how: "The flag line is set to favour recall — and capped so the system can never flag more than 40% of a cohort.",
    means: "More unnecessary check-ins, fewer missed students.",
    why: "Missing someone who needed help is worse than sending a friendly email that turned out to be unnecessary. The cap exists because a list of 300 names is not a signal.",
  },

  calibration: {
    term: "Calibration error",
    plain: "Whether “60%” actually means 60%.",
    how: "Group all predictions by their stated percentage, then check what fraction of each group really dropped out, and measure the gap.",
    means: "0.04 means the stated percentages are off by about 4 points on average — close enough to read literally.",
    why: "Without it, the model's numbers rank students correctly but the percentages are meaningless.",
    good: "Below 0.05 is good.",
  },

  confidenceInterval: {
    term: "Confidence interval",
    plain: "The honest range the true value probably sits in.",
    how: "Re-run the scoring thousands of times on random re-samples of the test students, and take the middle 95% of the answers.",
    means: "“0.84 (0.75–0.92)” means the real number is probably somewhere in that range — we tested on only 82 students.",
    why: "A single number implies a precision we don't have. The width of the range is part of the result.",
  },

  decisionThreshold: {
    term: "Flag line",
    plain: "The score above which a student gets flagged for attention.",
    how: "Chosen on a separate group of students the model never trained on, tuned to favour catching people, and capped at 40% of the cohort.",
    means: "Everyone above the line appears on the teacher's list.",
    why: "0.5 is an arbitrary default that suits almost no real problem.",
  },

  /* ------------------------------------------------------------------ */
  /* Fairness                                                            */
  /* ------------------------------------------------------------------ */

  demographicParity: {
    term: "Flag-rate gap",
    plain: "Does the system flag one group far more often than another?",
    how: "Work out the share flagged within each group, then take the biggest gap between two groups.",
    means: "0.13 means one group is flagged 13 percentage points more often than another.",
    why: "A gap isn't automatically unfair — groups can genuinely differ — which is why the real dropout rate is shown next to it.",
    good: "Closer to 0 is more even.",
  },

  equalisedOdds: {
    term: "Equalised odds",
    plain: "When the system gets it wrong, is it wrong equally often for every group?",
    how: "Compare, across groups, how often it correctly catches at-risk students and how often it falsely flags safe ones.",
    means: "A large gap means one group bears more of the system's mistakes.",
    why: "You can flag every group equally often and still make all your errors on one of them.",
    good: "Differences near 0, ratios near 1.",
  },

  consistency: {
    term: "Consistency",
    plain: "Do two students who behaved almost identically get similar scores?",
    how: "For each student, find the five students whose behaviour was most similar — deliberately ignoring their demographics — and check how close their scores are.",
    means: "0.88 means similar students usually get similar scores.",
    why: "This is fairness at the level of the individual, not the group.",
    good: "Closer to 1 is fairer.",
  },

  counterfactual: {
    term: "Counterfactual check",
    plain:
      "If we secretly changed a student's gender, age group or subject and re-ran the model, would their score change?",
    how: "Rewrite every sensitive attribute of every student to every possible value, re-run, and record the largest change.",
    means: "Ours is exactly zero — those attributes are never fed to the model, and this proves it rather than assuming it.",
    why: "It converts “we excluded that field” from a claim into a measurement.",
    good: "Exactly 0.",
  },

  /* ------------------------------------------------------------------ */
  /* Method                                                              */
  /* ------------------------------------------------------------------ */

  heldOut: {
    term: "Held-out students",
    plain: "Students the model was never allowed to learn from, kept aside to test it honestly.",
    how: "The cohort is split up front: most for learning, some for tuning, and a final group locked away for testing.",
    means: "Every score you see on this site is for a student the model has never seen before.",
    why: "Testing a model on students it memorised tells you nothing.",
  },

  noPeeking: {
    term: "No peeking at the future",
    plain: "When predicting week 5, the system may only use weeks 1 to 5. Never week 6.",
    how: "Enforced in four places, including inside the model itself, where later weeks are mathematically unreachable rather than merely withheld.",
    means: "The week-by-week results are real, not the result of accidental cheating.",
    why: "It's the easiest way to get beautiful results that mean nothing, and it's invisible unless you test for it.",
  },

  syntheticData: {
    term: "Synthetic data",
    plain: "Every student here is invented. No real person's data is used anywhere.",
    how: "Behaviour is simulated first, then who dropped out is decided from that behaviour plus a lot of deliberate randomness.",
    means: "It proves the system works end to end. It does not prove the model would work on real students.",
    why: "Real student records carry real privacy obligations that a portfolio project has no business taking on.",
  },

  baselines: {
    term: "Comparison against simpler models",
    plain: "We trained ten simpler models the same way and checked whether ours actually beats them.",
    how: "Same students, same splits, same settings — only the model differs.",
    means: "On this data ours does not come top. A plain Transformer scores higher.",
    why: "A comparison you only publish when you win isn't a comparison. We ship ours anyway because it's the only one that explains itself.",
  },
} as const satisfies Record<string, GlossaryEntry>;

export type GlossaryKey = keyof typeof GLOSSARY;
