// Builds G-ABRAG_presentation.pptx (structured deck: theme, layouts, sections, speaker notes).
// Every number comes from the project's result files (see the viva guide for sources).
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const ROOT = "E:/python project/additional_project/g-abrag";
const FIG = ROOT + "/paper/figures/";
const OUT = ROOT + "/presentation/G-ABRAG_presentation.pptx";

const THEME = {
  name: "G-ABRAG",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "151331", lt1: "FFFFFF", dk2: "4A4766", lt2: "F3F1FA",
    accent1: "00A37A", accent2: "F5A400", accent3: "E23A86", accent4: "6D4DFF", accent5: "F0602B", accent6: "1B8FE0",
    hlink: "1B8FE0", folHlink: "6D4DFF",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "G-ABRAG: Grounded and Calibrated Confidence for Adaptive Budgeted RAG";
pres.author = "Vishal Bharathi G";
pres.company = "IIIT Sri City";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK_TITLE",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.6, fontSize: 60, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 11.7, h: 1.2, fontSize: 22, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle" }, text: "" } },
    { text: { text: "G-ABRAG · Vishal Bharathi G · IIIT Sri City", options: { x: 0.6, y: 7.02, w: 6, h: 0.3, fontSize: 10, color: C.text2 } } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK_CONTENT",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});

// ------------------------------------------------------------------ helpers
let n = 0;
const nm = s => `${s}-${++n}`;
function card(slide, x, y, w, h, tint, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.12, objectName: nm("card"),
    fill: { color: tint, transparency: opts.transparency ?? 86 }, line: { color: tint, transparency: 100 },
  });
}
function badge(slide, x, y, label, color, size = 0.62) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: size, h: size, fill: { color }, line: { color, transparency: 100 }, objectName: nm("badge") });
  slide.addText(label, { x, y, w: size, h: size, fontSize: size > 0.6 ? 20 : 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: nm("badgeText") });
}
function text(slide, s, x, y, w, h, o = {}) {
  slide.addText(s, { x, y, w, h, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: nm("text"), ...o });
}
function stat(slide, x, y, w, big, label, color) {
  text(slide, big, x, y, w, 0.85, { fontSize: 40, bold: true, color, fontFace: "Cambria" });
  text(slide, label, x, y + 0.88, w, 0.7, { fontSize: 13, color: C.text2 });
}
const chartBase = (extra = {}) => ({
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: HEX.dk1,
  valGridLine: { color: "E3E0EE", size: 0.75 }, catGridLine: { style: "none" },
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.dk2, titleFontFace: "+mn-lt", titleColor: HEX.dk1, titleFontSize: 14,
  ...extra,
});

// ================================================================== 1. title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Opening" });
s.addText("G-ABRAG", { placeholder: "title" });
s.addText("Grounded and Calibrated Confidence for Adaptive Budgeted Retrieval-Augmented Generation", { placeholder: "body" });
[["00A37A", 0.8], ["F5A400", 1.25], ["E23A86", 1.7], ["6D4DFF", 2.15]].forEach(([c, x]) =>
  s.addShape(pres.shapes.OVAL, { x, y: 1.35, w: 0.32, h: 0.32, fill: { color: c }, line: { color: c, transparency: 100 }, objectName: nm("dot") }));
text(s, "Vishal Bharathi G", 0.8, 5.55, 8, 0.45, { fontSize: 22, bold: true, color: C.background1 });
text(s, "B.Tech Artificial Intelligence and Data Science · Indian Institute of Information Technology Sri City", 0.8, 6.02, 11.5, 0.4, { fontSize: 15, color: C.background2 });
s.addNotes(`Good morning. My project is G-ABRAG: Grounded and Calibrated Confidence for Adaptive Budgeted Retrieval-Augmented Generation.
In one sentence: I made a question-answering system that reads documents, checks whether its own answer is really written in those documents, and turns that check into a trustworthy probability of being right. The system then uses that probability to decide when to stop searching and which of its answers to trust.
I will cover the problem, my three ideas, the experiments and results, a live demo, and what did and did not work.`);

// ================================================================== 2. problem
pres.addSection({ title: "Problem" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("Fixed retrieval wastes effort and misses answers", { placeholder: "title" });
const prob = [
  ["Easy question", "Five passages already contain the answer. Reading fifteen costs three times the tokens and can confuse the model.", HEX.accent6, "1"],
  ["Hard question", "The answer is not in the first five passages. A fixed small K never finds it.", HEX.accent5, "2"],
  ["Adaptive retrieval", "Read five passages, check the answer, read five more only when unsure, for at most three rounds.", HEX.accent1, "3"],
];
prob.forEach(([h, b, c, k], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.55, 3.8, 3.6, c);
  badge(s, x + 0.3, 1.85, k, c);
  text(s, h, x + 0.3, 2.65, 3.2, 0.5, { fontSize: 22, bold: true, fontFace: "Cambria" });
  text(s, b, x + 0.3, 3.2, 3.2, 1.8, { fontSize: 16, color: C.text2 });
});
card(s, 0.6, 5.45, 12.1, 1.25, HEX.dk1, { transparency: 0 });
text(s, "The whole adaptive loop depends on one number: the confidence score that says “stop” or “read more”. If that number is wrong, the loop is wrong.", 0.95, 5.62, 11.4, 0.95, { fontSize: 19, bold: true, color: C.background1, valign: "middle" });
s.addNotes(`Retrieval-augmented generation, or RAG, means the language model first retrieves passages from a document collection and then answers using them.
Most systems always read a fixed number of passages. For an easy question that is wasteful: the answer is already in the first five, and reading fifteen triples the cost and can even confuse a small model. For a hard question, five may not be enough.
Adaptive retrieval fixes this: read five passages, check the answer, and read five more only when unsure, up to three rounds.
But everything depends on one number, the confidence score. That number decides whether to stop. My work is about making that number trustworthy.`);

// ================================================================== 3. what is broken
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("The usual confidence score is broken in three ways", { placeholder: "title" });
const broken = [
  ["0.35", "AUROC of the embedding “grounding” signal on a commercial model, worse than a coin flip (0.5)", HEX.accent5, "It compares a two-word answer with whole hundred-word passages"],
  ["0.7 · 0.05 · 0.25", "hand-set weights and a hand-set threshold of 0.6", HEX.accent4, "Nobody checked whether these numbers suit a new model or dataset"],
  ["0.30", "expected calibration error: a score of 0.7 does not mean 70% of answers are right", HEX.accent3, "So the stop threshold has no real meaning"],
];
broken.forEach(([big, lab, c, why], i) => {
  const y = 1.5 + i * 1.75;
  card(s, 0.6, y, 12.1, 1.5, c);
  text(s, big, 0.95, y + 0.2, 3.6, 1.0, { fontSize: 36, bold: true, color: c, fontFace: "Cambria", valign: "middle" });
  text(s, lab, 4.6, y + 0.22, 7.8, 0.6, { fontSize: 17, bold: true });
  text(s, why, 4.6, y + 0.85, 7.8, 0.5, { fontSize: 15, color: C.text2 });
});
s.addNotes(`The standard training-free score, used by budgeted adaptive RAG, adds three signals with fixed weights: the model's token certainty, an embedding similarity between the answer and the evidence, and the spread of the reranker scores.
I found three problems. First, the embedding signal compares a two-word answer with hundred-word passages. Its AUROC on the public traces of a commercial model is 0.35, which is worse than tossing a coin.
Second, the weights 0.7, 0.05 and 0.25 and the threshold 0.6 are set by hand.
Third, the output is not a probability. When the score says 0.7, far fewer than 70 percent of the answers are right; the calibration error is as high as 0.30. So the threshold of 0.6 does not mean anything precise.`);

// ================================================================== 4. at a glance
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("G-ABRAG at a glance: three ideas in one loop", { placeholder: "title" });
s.addImage({ path: FIG + "fig1_pipeline.png", x: 0.6, y: 1.35, w: 12.1, h: 3.33, objectName: nm("pipeline"), altText: "G-ABRAG pipeline diagram" });
const ideas = [["1", "Ground the answer", "Is the answer written in the evidence, at its own length?", HEX.accent2],
  ["2", "Calibrate", "Seven signals → one true probability of being right", HEX.accent1],
  ["3", "Best answer", "Return the most trustworthy answer seen, not the last", HEX.accent3]];
ideas.forEach(([k, h, b, c], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 4.95, 3.8, 1.8, c);
  badge(s, x + 0.25, 5.2, k, c, 0.55);
  text(s, h, x + 0.95, 5.2, 2.7, 0.5, { fontSize: 19, bold: true, fontFace: "Cambria" });
  text(s, b, x + 0.95, 5.72, 2.7, 0.95, { fontSize: 14, color: C.text2 });
});
s.addNotes(`Here is the whole system. The grey parts are a standard RAG pipeline: hybrid search with BM25 and dense embeddings, a cross-encoder reranker, and a language model that answers from the top K passages.
The blue parts are my contributions. Idea one: ground the answer, meaning check whether the answer is actually written in the evidence, at the answer's own length. Idea two: calibrate, meaning combine seven signals into a real probability that the answer is correct. Idea three: best-answer selection, meaning return the most trustworthy answer seen across the rounds instead of simply the last one.
The language model and the retriever are not retrained. Everything I add is cheap and works with any model.`);

// ================================================================== 5. idea 1
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Idea 1 · Find the answer inside the evidence", { placeholder: "title" });
card(s, 0.6, 1.4, 5.7, 5.3, HEX.accent2);
text(s, "Lexical grounding g_lex", 0.95, 1.65, 5.1, 0.5, { fontSize: 22, bold: true, fontFace: "Cambria" });
s.addText([
  { text: "Normalise the answer (lower-case, no punctuation or articles)", options: { bullet: true, breakLine: true } },
  { text: "Slide a window of the answer's length (+2 words) over every passage", options: { bullet: true, breakLine: true } },
  { text: "Score = best word-overlap F1 between answer and window", options: { bullet: true, breakLine: true } },
  { text: "Plus a yes/no flag: does the answer appear verbatim?", options: { bullet: true, breakLine: true } },
  { text: "About 1 millisecond, no extra model", options: { bullet: true } },
], { x: 0.95, y: 2.25, w: 5.1, h: 2.8, fontSize: 16, color: C.text1, paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
text(s, "Optional: an NLI model checks entailment (g_nli). S₂* = ½ g_lex + ½ g_nli", 0.95, 5.35, 5.1, 0.9, { fontSize: 14, color: C.text2, italic: true });
text(s, "Real example from the test set: “What was left in Pandora's Box after all the evil escaped?”", 6.7, 1.45, 6.0, 0.8, { fontSize: 16, bold: true });
card(s, 6.7, 2.35, 6.0, 1.75, HEX.accent5);
text(s, "Round 1 answer", 6.95, 2.5, 3, 0.35, { fontSize: 12, bold: true, color: HEX.accent5 });
text(s, "“Only Hope was left in Pandora's Box after all the evil escaped.”", 6.95, 2.85, 5.5, 0.7, { fontSize: 16 });
text(s, "g_lex 0.36 · not a span of the evidence · exact match ✗", 6.95, 3.6, 5.5, 0.4, { fontSize: 13, color: C.text2 });
card(s, 6.7, 4.3, 6.0, 1.75, HEX.accent1);
text(s, "Round 3 answer", 6.95, 4.45, 3, 0.35, { fontSize: 12, bold: true, color: HEX.accent1 });
s.addText([{ text: "“…all the evils flew out, leaving only \"", options: {} }, { text: "Hope", options: { bold: true, highlight: "F5D27A" } }, { text: "\" inside…”  →  answer: Hope", options: {} }],
  { x: 6.95, y: 4.8, w: 5.5, h: 0.6, fontSize: 16, color: C.text1, margin: 0, isTextBox: true, objectName: nm("hl") });
text(s, "g_lex 1.00 · verbatim span · exact match ✓", 6.95, 5.55, 5.5, 0.4, { fontSize: 13, color: C.text2 });
text(s, "The old embedding score could not tell these two apart.", 6.7, 6.25, 6.0, 0.45, { fontSize: 14, italic: true, color: C.text2 });
s.addNotes(`Idea one is the grounding signal. Instead of comparing embeddings of very different lengths, I normalise the answer and slide a window of about the answer's own length over every passage, and take the best word-overlap F1 score. I also record a yes-or-no flag for an exact verbatim match. This costs about one millisecond and needs no extra model.
Here is a real example from the test set. Asked what was left in Pandora's box, the model first answered with a whole sentence. That is not a short span of the evidence, so g_lex is only 0.36, and indeed it fails the exact-match check. After reading more passages, the model answered "Hope", which appears verbatim in the evidence, so g_lex is 1.0, and it is correct.
I also tried an NLI entailment model as a second grounding check; I will show later that it did not help, and the cheap lexical check does all the work.`);

// ================================================================== 6. idea 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Idea 2 · Seven signals, one calibrated probability", { placeholder: "title" });
const feats = [["S₁", "token certainty", HEX.accent4], ["S₂*", "grounding", HEX.accent1], ["S₃", "reranker spread", HEX.accent6], ["g_lex", "span match", HEX.accent2],
  ["g_nli", "entailment", HEX.accent3], ["exact", "verbatim flag", "6AA800"], ["K", "passages read", HEX.dk2]];
feats.forEach(([a, b], i) => {
  const c = feats[i][2], x = 0.6 + (i % 4) * 1.55, y = 1.45 + Math.floor(i / 4) * 1.2;
  card(s, x, y, 1.42, 1.05, c, { transparency: 80 });
  text(s, a, x, y + 0.12, 1.42, 0.45, { fontSize: 20, bold: true, color: c, align: "center", fontFace: "Cambria" });
  text(s, b, x, y + 0.6, 1.42, 0.35, { fontSize: 12, color: C.text2, align: "center" });
});
card(s, 0.6, 4.0, 6.1, 1.25, HEX.dk1, { transparency: 0 });
text(s, "p(correct) = σ( b + Σ wⱼ · standardised xⱼ )", 0.85, 4.15, 5.7, 0.55, { fontSize: 20, bold: true, color: C.background1, fontFace: "Cambria" });
text(s, "L2-regularised logistic regression · 7 weights + bias · readable", 0.85, 4.72, 5.7, 0.4, { fontSize: 14, color: C.background2 });
text(s, "The language model is never trained. Only this small calibrator is fitted.", 0.6, 5.5, 6.1, 0.8, { fontSize: 15, color: C.text2, italic: true });
text(s, "Leakage-free protocol", 7.2, 1.45, 5.5, 0.5, { fontSize: 22, bold: true, fontFace: "Cambria" });
const proto = [["Split by question", "40% dev · 60% test, seed 42; a question never sits on both sides"],
  ["Fit on dev only", "regularisation chosen by 5-fold CV grouped by question"],
  ["Choose τ on dev", "on cross-fitted predictions, at the baseline's retrieval cost"],
  ["Freeze, then test", "weights and τ fixed before any test question is used"]];
proto.forEach(([h, b], i) => {
  const y = 2.05 + i * 1.15;
  badge(s, 7.2, y, String(i + 1), HEX.accent1, 0.5);
  text(s, h, 7.9, y - 0.02, 4.8, 0.4, { fontSize: 17, bold: true });
  text(s, b, 7.9, y + 0.4, 4.8, 0.6, { fontSize: 14, color: C.text2 });
});
s.addNotes(`Idea two is calibration. I collect seven signals per round: token certainty, the grounding signals, the reranker spread, the verbatim flag, and the number of passages read. A logistic regression with L2 regularisation turns them into one probability that the answer is exactly right. It has only seven weights and a bias, so it is easy to read and explain, and the language model itself is never trained.
The protocol is strict to avoid data leakage. I split by question, not by round, into 40 percent dev and 60 percent test. The model is fitted only on dev, with the regularisation strength chosen by grouped cross-validation. The stopping threshold is chosen on cross-fitted dev predictions at the same retrieval cost as the baseline. Then everything is frozen before touching the test set.`);

// ================================================================== 7. idea 3
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Idea 3 · Return the best answer, not the last", { placeholder: "title" });
text(s, "Real test question: “In UK currency, how many sides does a twenty pence piece have?”  Gold answer: seven", 0.6, 1.35, 12.1, 0.5, { fontSize: 16, bold: true });
const rounds = [["Round 1 · 5 passages", "seven", "0.09", "0.54", "✓ right", HEX.accent1], ["Round 2 · 10 passages", "“The twenty pence piece has two sides.”", "0.00", "0.58", "✗ wrong", HEX.accent5],
  ["Round 3 · 15 passages", "Two", "0.00", "0.31", "✗ wrong", HEX.accent5]];
rounds.forEach(([h, a, p, hand, ok, c], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 2.05, 3.8, 2.75, c);
  text(s, h, x + 0.3, 2.25, 3.2, 0.4, { fontSize: 14, bold: true, color: c });
  text(s, a, x + 0.3, 2.7, 3.2, 1.2, { fontSize: i === 1 ? 18 : 28, bold: true, fontFace: "Cambria" });
  text(s, `${ok} · p = ${p} · baseline ${hand}`, x + 0.3, 4.15, 3.3, 0.45, { fontSize: 13, color: C.text2 });
});
card(s, 0.6, 5.1, 5.95, 1.6, HEX.accent5);
text(s, "Hand-weighted baseline", 0.9, 5.25, 5.4, 0.4, { fontSize: 16, bold: true, color: HEX.accent5 });
text(s, "never reaches 0.60, reads all three rounds and returns the last answer, “Two” → wrong", 0.9, 5.68, 5.4, 0.9, { fontSize: 15 });
card(s, 6.75, 5.1, 5.95, 1.6, HEX.accent1);
text(s, "G-ABRAG + best answer", 7.05, 5.25, 5.4, 0.4, { fontSize: 16, bold: true, color: HEX.accent1 });
text(s, "also reads all three rounds, but returns the answer with the highest p: “seven” from round 1 → right", 7.05, 5.68, 5.4, 0.9, { fontSize: 15 });
s.addNotes(`Idea three uses the probability a second time. Because G-ABRAG's output is a real probability, answers from different rounds can be compared.
Here is a real test question: how many sides does a twenty pence piece have? With five passages the model correctly says "seven". With more passages it gets confused and says "two". Neither system is confident enough to stop early, so both read all three rounds. The baseline returns the last answer, "Two", which is wrong. G-ABRAG returns the answer with the highest probability, "seven" from round one, which is right.
This matters because I found that extra passages turn right answers into wrong ones about as often as the other way round, especially for small models.`);

// ================================================================== 8. setup
pres.addSection({ title: "Experiments" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
s.addText("Setup: real data, two open models, one laptop GPU", { placeholder: "title" });
stat(s, 0.6, 1.5, 2.9, "1,600", "questions: 1,000 HotpotQA (multi-hop) + 600 TriviaQA (factoid)", HEX.accent6);
stat(s, 3.7, 1.5, 2.9, "18,229", "Wikipedia passages in the two pooled search corpora", HEX.accent2);
stat(s, 6.8, 1.5, 2.9, "10,050", "answers generated by Qwen2.5-1.5B and Llama-3.2-3B", HEX.accent4);
stat(s, 9.9, 1.5, 2.8, "4 GB", "one RTX 3050 laptop GPU · $0 of API cost", HEX.accent3);
card(s, 0.6, 3.6, 6.0, 3.1, HEX.accent1);
text(s, "Protocol", 0.9, 3.8, 5.4, 0.45, { fontSize: 20, bold: true, fontFace: "Cambria" });
s.addText([
  { text: "Test split: 600 HotpotQA + 360 TriviaQA questions", options: { bullet: true, breakLine: true } },
  { text: "Answers at every depth (K = 5, 10, 15) so every policy is evaluated exactly", options: { bullet: true, breakLine: true } },
  { text: "Paired bootstrap (10,000 resamples) and McNemar tests", options: { bullet: true, breakLine: true } },
  { text: "Seed 42 everywhere; all outputs cached", options: { bullet: true } },
], { x: 0.9, y: 4.3, w: 5.5, h: 2.3, fontSize: 15, color: C.text1, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
card(s, 6.8, 3.6, 5.9, 3.1, HEX.accent4);
text(s, "Baseline verified first", 7.1, 3.8, 5.3, 0.45, { fontSize: 20, bold: true, fontFace: "Cambria" });
s.addText([
  { text: "Hand-weighted budgeted loop rebuilt from its public code", options: { bullet: true, breakLine: true } },
  { text: "44 of 44 published headline numbers reproduced exactly from its logs", options: { bullet: true, breakLine: true } },
  { text: "Retrieval recall table reproduced exactly", options: { bullet: true, breakLine: true } },
  { text: "Same retriever, prompt and model for both systems", options: { bullet: true } },
], { x: 7.1, y: 4.3, w: 5.4, h: 2.3, fontSize: 15, color: C.text1, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
s.addNotes(`For experiments I used two standard datasets: HotpotQA, which needs multi-hop reasoning, and TriviaQA, which is factoid. That is 1,600 questions searched over about 18,000 Wikipedia passages. I ran two open models, Qwen 2.5 with 1.5 billion parameters and Llama 3.2 with 3 billion parameters, generating about ten thousand answers, all on one 4-gigabyte laptop GPU with zero API cost.
I generated the answer at every depth, five, ten and fifteen passages, so every stopping rule can be evaluated exactly without rerunning the model. Significance is tested with paired bootstrap and McNemar tests.
Importantly, I first verified the baseline: I rebuilt the hand-weighted budgeted loop from its public code and reproduced all 44 published headline numbers exactly. Both systems use the same retriever, prompt and model, so the comparison is fair.`);

// ================================================================== 9. result: grounding signal (native chart)
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Result 1 · Grounding beats the old signal everywhere", { placeholder: "title" });
const cats = ["Qwen · Hotpot", "Qwen · Trivia", "Llama · Hotpot", "Llama · Trivia", "Claude · Hotpot", "Claude · Trivia"];
s.addChart(pres.charts.BAR, [
  { name: "Old embedding signal S₂", labels: cats, values: [0.454, 0.510, 0.518, 0.610, 0.351, 0.377] },
  { name: "Our grounding signal S₂*", labels: cats, values: [0.592, 0.640, 0.630, 0.720, 0.621, 0.673] },
], chartBase({
  x: 0.6, y: 1.35, w: 8.3, h: 5.4, barDir: "col", barGapWidthPct: 60,
  chartColors: [HEX.accent5, HEX.accent1], showLegend: true, legendPos: "b",
  valAxisMinVal: 0.3, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  showTitle: true, title: "AUROC for predicting a correct answer (0.5 = coin flip)", objectName: nm("chart"),
}));
card(s, 9.2, 1.45, 3.5, 5.25, HEX.accent1);
text(s, "+0.27", 9.5, 1.7, 3.0, 0.8, { fontSize: 40, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "and +0.30 AUROC on the commercial model's public traces (0.35 → 0.62, 0.38 → 0.67)", 9.5, 2.55, 2.95, 1.3, { fontSize: 14, color: C.text2 });
text(s, "+0.14 · +0.17", 9.5, 4.0, 3.0, 0.6, { fontSize: 26, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "on our own Qwen test questions, both p < 0.001", 9.5, 4.6, 2.95, 0.7, { fontSize: 14, color: C.text2 });
text(s, "The lexical part g_lex carries the gain; the NLI part stays near chance.", 9.5, 5.45, 2.95, 1.1, { fontSize: 14, italic: true });
s.addNotes(`First result: does the grounding signal work? AUROC measures how well a signal separates right answers from wrong ones; 0.5 is a coin flip and 1.0 is perfect.
Orange is the old embedding signal, green is my grounding signal. Mine is higher on every one of the six traces. The biggest jump is on the commercial model Claude, from 0.35, worse than chance, to 0.62 and 0.67. On my own Qwen test questions the gain is 0.14 and 0.17, both highly significant.
Breaking it down, the gain comes from the lexical span match. The NLI entailment part stays near chance, which I discuss later.`);

// ================================================================== 10. result: calibration (native charts)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Result 2 · The confidence becomes a real probability", { placeholder: "title" });
const sets = ["Qwen · HotpotQA", "Qwen · TriviaQA", "Llama · HotpotQA", "Llama · TriviaQA"];
s.addChart(pres.charts.BAR, [
  { name: "Hand-weighted baseline", labels: sets, values: [0.303, 0.195, 0.275, 0.200] },
  { name: "G-ABRAG", labels: sets, values: [0.036, 0.075, 0.046, 0.069] },
], chartBase({
  x: 0.6, y: 1.35, w: 6.2, h: 5.35, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent5, HEX.accent1],
  showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 0.35, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  showTitle: true, title: "Expected calibration error (lower is better)", objectName: nm("chart"),
}));
s.addImage({ path: FIG + "fig3_reliability.png", x: 7.56, y: 1.35, w: 3.35 * 968 / 692, h: 3.35, objectName: nm("rel"), altText: "Reliability diagram" });
card(s, 7.1, 4.9, 5.6, 1.8, HEX.accent1);
text(s, "AUROC gain in all 4 settings", 7.4, 5.05, 5.0, 0.4, { fontSize: 16, bold: true });
text(s, "+0.056 · +0.029 · +0.019 · +0.017", 7.4, 5.45, 5.0, 0.55, { fontSize: 24, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "all significant (p ≤ 0.042), measured on identical answers", 7.4, 6.05, 5.0, 0.45, { fontSize: 13, color: C.text2 });
s.addNotes(`Second result: calibration. Expected calibration error measures how far a confidence score is from the true accuracy. For the hand-weighted baseline it is between 0.20 and 0.30. G-ABRAG brings it down to between 0.04 and 0.07 in all four settings, between 2.6 and 8.4 times lower.
The reliability diagram on the right shows the same thing: the green G-ABRAG line follows the diagonal, meaning that when G-ABRAG says 70 percent, about 70 percent of those answers are right. The baseline's orange line does not.
G-ABRAG also separates right from wrong answers better: AUROC improves in all four settings, by 0.056, 0.029, 0.019 and 0.017, all statistically significant. These are measured on exactly the same answers, so the only difference is the confidence.`);

// ================================================================== 11. result: accuracy (native table)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Result 3 · Better answers with best-answer selection", { placeholder: "title" });
const hdr = o => ({ text: o, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 14, align: "center", valign: "middle" } });
const cell = (o, opt = {}) => ({ text: o, options: { fontSize: 15, align: "center", valign: "middle", color: HEX.dk1, ...opt } });
const rowsT = [
  [hdr("Setting (test questions)"), hdr("Baseline EM"), hdr("G-ABRAG, same cost"), hdr("G-ABRAG + best answer"), hdr("Gain · p-value")],
  [cell("Qwen · HotpotQA (600)", { align: "left" }), cell("39.0"), cell("39.7"), cell("41.0", { bold: true, color: HEX.accent1 }), cell("+2.0 · p = 0.023")],
  [cell("Qwen · TriviaQA (360)", { align: "left" }), cell("49.7"), cell("52.8", { bold: true, color: HEX.accent1 }), cell("51.7"), cell("+3.1 · p < 0.001 (same cost)")],
  [cell("Llama · HotpotQA (600)", { align: "left" }), cell("40.8"), cell("41.8"), cell("43.7", { bold: true, color: HEX.accent1 }), cell("+2.8 · p = 0.006")],
  [cell("Llama · TriviaQA (360)", { align: "left" }), cell("53.6"), cell("53.3"), cell("55.3", { bold: true, color: HEX.accent1 }), cell("+1.7 · p = 0.031")],
];
s.addTable(rowsT, { x: 0.6, y: 1.4, w: 12.1, colW: [3.1, 1.9, 2.3, 2.5, 2.3], rowH: 0.55, border: { type: "solid", pt: 0.75, color: "E3E0EE" }, fill: { color: "FFFFFF" }, objectName: nm("table") });
card(s, 0.6, 4.55, 3.85, 2.15, HEX.accent1);
text(s, "+1.7 to +2.8", 0.85, 4.7, 3.4, 0.7, { fontSize: 30, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "exact-match points over the baseline with best-answer selection, in all 4 settings", 0.85, 5.4, 3.4, 1.2, { fontSize: 14, color: C.text2 });
card(s, 4.65, 4.55, 3.85, 2.15, HEX.accent6);
text(s, "51% fewer tokens", 4.9, 4.7, 3.4, 0.7, { fontSize: 28, bold: true, color: HEX.accent6, fontFace: "Cambria" });
text(s, "than always reading 15 passages (1,074 vs 2,193 per question, Qwen · HotpotQA), with equal or better accuracy", 4.9, 5.4, 3.4, 1.2, { fontSize: 14, color: C.text2 });
card(s, 8.7, 4.55, 4.0, 2.15, HEX.accent3);
text(s, "Honest note", 8.95, 4.7, 3.5, 0.45, { fontSize: 18, bold: true, color: HEX.accent3 });
text(s, "At exactly the same cost the gain is significant in 1 of 4 settings; best-answer uses 0.18–0.94 more rounds.", 8.95, 5.2, 3.5, 1.4, { fontSize: 14, color: C.text2 });
s.addNotes(`Third result: accuracy. The table shows exact match on the test questions.
With best-answer selection, G-ABRAG beats the hand-weighted baseline in all four settings, by 1.7 to 2.8 exact-match points, significant in three of four. On TriviaQA with Qwen, even at exactly the same retrieval cost, G-ABRAG gains 3.1 points with p below 0.001.
It is also efficient: compared with always reading fifteen passages, it uses about half the tokens with equal or better accuracy.
To be honest about the limits: at exactly matched cost the gain is significant in one of the four settings, and best-answer selection reads a few more passages on average. I report this openly in the paper.`);

// ================================================================== 12. commercial model
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Result 4 · It transfers to a commercial model", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Hand-weighted score", labels: ["Claude Haiku · HotpotQA", "Claude Haiku · TriviaQA"], values: [0.751, 0.733] },
  { name: "G-ABRAG (cross-fitted)", labels: ["Claude Haiku · HotpotQA", "Claude Haiku · TriviaQA"], values: [0.845, 0.872] },
], chartBase({
  x: 0.6, y: 1.35, w: 7.2, h: 5.35, barDir: "col", barGapWidthPct: 70, chartColors: [HEX.accent5, HEX.accent1],
  showLegend: true, legendPos: "b", valAxisMinVal: 0.5, valAxisMaxVal: 0.95, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  showTitle: true, title: "AUROC of the confidence on the returned answers (200 questions each)", objectName: nm("chart"),
}));
stat(s, 8.2, 1.6, 4.5, "+0.095", "AUROC on HotpotQA (p = 0.004)", HEX.accent1);
stat(s, 8.2, 3.25, 4.5, "+0.139", "AUROC on TriviaQA (p < 0.001)", HEX.accent1);
stat(s, 8.2, 4.9, 4.5, "0.33 → 0.04", "calibration error on HotpotQA", HEX.accent3);
s.addNotes(`Fourth result: does it generalise beyond the models I ran? The baseline's authors published per-question traces of a commercial model, Claude Haiku. I applied G-ABRAG's signals and calibrator to those traces with cross-fitting.
AUROC rises from 0.751 to 0.845 on HotpotQA and from 0.733 to 0.872 on TriviaQA, and the calibration error falls from 0.33 to 0.04. So the method is not tied to one model: it works for a large commercial model as well.`);

// ================================================================== 13. what it learned + NLI
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("What the model learned · NLI is not needed", { placeholder: "title" });
s.addChart(pres.charts.BAR, [{ name: "Standardised weight", labels: ["exact match", "S₁ certainty", "S₃ spread", "g_nli", "K passages", "g_lex (given exact)"], values: [3.30, 0.62, 0.02, -0.04, -0.04, -2.59] }],
  chartBase({
    x: 0.6, y: 1.35, w: 6.6, h: 5.35, barDir: "bar", chartColors: [HEX.accent1], invertIfNegative: true, invertedColors: [HEX.accent5],
    showLegend: false, catAxisLabelPos: "low", valAxisMinVal: -3, valAxisMaxVal: 4, valAxisMajorUnit: 1, valAxisLabelFormatCode: "0",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00;-0.00", catAxisOrientation: "maxMin",
    showTitle: true, title: "Learned weights · Qwen · HotpotQA", objectName: nm("chart"),
  }));
card(s, 7.5, 1.45, 5.2, 2.45, HEX.accent1);
text(s, "Verbatim match + token certainty", 7.8, 1.65, 4.7, 0.45, { fontSize: 17, bold: true });
text(s, "carry the model. A near-miss (high g_lex but no exact match) counts against the answer: it is usually a paraphrase, a misspelling or a full sentence.", 7.8, 2.1, 4.7, 1.7, { fontSize: 14, color: C.text2 });
card(s, 7.5, 4.15, 5.2, 2.55, HEX.accent3);
text(s, "NLI adds cost, not accuracy", 7.8, 4.35, 4.7, 0.45, { fontSize: 17, bold: true });
text(s, "Entailment AUROC 0.45–0.59 for five hypothesis templates; removing it changes no metric. It costs 45–193 ms per round against about 1 ms for g_lex, so the recommended setup is lexical-only.", 7.8, 4.8, 4.7, 1.8, { fontSize: 14, color: C.text2 });
s.addNotes(`Because the calibrator is a small logistic model, we can read what it learned. The biggest positive weight is the verbatim exact-match flag, followed by token certainty. Interestingly, the graded lexical score gets a negative weight once exact match is known: an answer that almost but not exactly matches the evidence is usually a paraphrase, a misspelling or a full sentence, and those fail exact match.
The NLI entailment signal gets almost zero weight. I tested five hypothesis templates on the dev set and all are near chance. Removing NLI changes no metric, while it costs 45 to 193 milliseconds per round, compared with about one millisecond for the lexical check. So the recommended configuration is lexical-only: the same quality with no extra model.`);

// ================================================================== 14. limits
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("What did not work, and what I learned from it", { placeholder: "title" });
const lim = [
  ["Equal-cost accuracy", "Significant in only 1 of 4 settings. Small models gain little from extra passages: answers flip right→wrong about as often as wrong→right.", HEX.accent5],
  ["Verbatim distractors", "5 of 20 hand-inspected cases were wrong answers copied exactly from a distractor passage. No lexical check can catch these.", HEX.accent4],
  ["Stopping on “unknown”", "In 2 of 20 cases the loop stopped on an abstention because the cost-matched threshold is low. Easy fix: never stop on “unknown”.", HEX.accent6],
  ["Exact-match metric", "Verbose but correct answers count as wrong, which shapes what the calibrator learns. An answer-equivalence metric is future work.", HEX.accent3],
];
lim.forEach(([h, b, c], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 2.7;
  card(s, x, y, 5.95, 2.45, c);
  badge(s, x + 0.3, y + 0.3, "!", c, 0.5);
  text(s, h, x + 1.0, y + 0.3, 4.7, 0.5, { fontSize: 19, bold: true, fontFace: "Cambria" });
  text(s, b, x + 1.0, y + 0.9, 4.7, 1.45, { fontSize: 15, color: C.text2 });
});
s.addNotes(`I also want to be clear about what did not work, because a careful negative result is part of good research.
First, at exactly equal cost, the accuracy gain is significant in only one of four settings. The reason is that small models gain little from extra passages: their answers flip from right to wrong about as often as from wrong to right. That is exactly why best-answer selection helps more than a stopping rule.
Second, I inspected 20 disagreement cases by hand. Five were wrong answers copied verbatim from a distractor passage; no lexical check can catch those.
Third, in two cases the loop stopped on an "unknown" answer, which has an easy fix.
Finally, exact match penalises long but correct answers, which shapes what the calibrator learns.`);

// ================================================================== 15. website
pres.addSection({ title: "Demo" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo" });
s.addText("Live demo · an interactive website", { placeholder: "title" });
const flow = [["Swarm", "600 real answers as dots", HEX.accent1], ["How it works", "animated loop diagram", HEX.accent6], ["Live demo", "real questions, round by round", HEX.accent4],
  ["Game", "beat the calibrator", HEX.accent3], ["Train it", "fit the model in the browser", HEX.accent6], ["Playground", "your own text, live", HEX.accent2],
  ["Results", "interactive charts", HEX.accent1], ["Apps", "help-desk chat + cost", HEX.accent5]];
flow.forEach(([h, b, c], i) => {
  const x = 0.6 + (i % 4) * 3.1, y = 1.45 + Math.floor(i / 4) * 1.75;
  card(s, x, y, 2.9, 1.5, c);
  badge(s, x + 0.2, y + 0.2, String(i + 1), c, 0.48);
  text(s, h, x + 0.85, y + 0.22, 1.95, 0.45, { fontSize: 17, bold: true, fontFace: "Cambria" });
  text(s, b, x + 0.85, y + 0.7, 1.95, 0.7, { fontSize: 13, color: C.text2 });
});
card(s, 0.6, 5.1, 12.1, 1.6, HEX.dk1, { transparency: 0 });
text(s, "Training in the browser reproduces the paper exactly: AUROC 0.711 and calibration error 0.036 in 8 Newton steps (~30 ms).", 0.95, 5.25, 11.4, 0.55, { fontSize: 17, bold: true, color: C.background1 });
text(s, "Terminal demo: python scripts\\demo_live.py \"your question\"  runs retrieval, the LLM and G-ABRAG live on the GPU.", 0.95, 5.85, 11.4, 0.6, { fontSize: 15, color: C.background2, fontFace: "Consolas" });
s.addNotes(`Now the live demo. I built an interactive website on top of the real results. It has eight parts.
One: a swarm where each dot is one of 600 real test answers; switching from the baseline score to G-ABRAG's probability visibly separates right from wrong answers.
Two: an animated diagram of the loop. Three: a live demo that steps through real test questions round by round, highlighting the sentence that grounds the answer. Four: a game where you try to beat the calibrator. Five: you can train the calibrator inside the browser; it reproduces the paper's numbers exactly, AUROC 0.711 and calibration error 0.036. Six: a playground for your own text. Seven: interactive results. Eight: an application, a help-desk chat that answers with a citation or hands over to a human.
I can also run the full pipeline live in the terminal on any new question.
[Switch to the website now, and use the Presenter tour button.]`);

// ================================================================== 16. applications
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo" });
s.addText("Where a calibrated confidence is useful", { placeholder: "title" });
const apps = [["Customer-support assistants", "Answer from help articles when p(correct) is high; hand the rest to an agent with the grounding sentence attached.", HEX.accent1, "Escalation threshold"],
  ["Enterprise document search", "Stop after five passages for easy questions; spend extra retrieval only where the answer is not grounded yet.", HEX.accent6, "Retrieval budget"],
  ["Clinical and legal reading aids", "Show only verbatim, high-confidence answers; otherwise say “not found in the documents” and keep a human in charge.", HEX.accent3, "Abstain below target"],
  ["Study and tutoring tools", "Highlight the exact sentence behind every answer so students verify instead of trusting the model.", HEX.accent2, "Grounded citations"]];
apps.forEach(([h, b, c, k], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 2.7;
  card(s, x, y, 5.95, 2.45, c);
  text(s, k.toUpperCase(), x + 0.35, y + 0.25, 5.3, 0.35, { fontSize: 12, bold: true, color: c, charSpacing: 1 });
  text(s, h, x + 0.35, y + 0.62, 5.3, 0.5, { fontSize: 20, bold: true, fontFace: "Cambria" });
  text(s, b, x + 0.35, y + 1.2, 5.3, 1.15, { fontSize: 15, color: C.text2 });
});
s.addNotes(`Why is this useful? Because a calibrated probability is something a product can act on.
A customer-support assistant can answer automatically when the probability is high and hand the rest to a human agent, with the grounding sentence attached. An enterprise search system can stop after five passages for easy questions and spend extra retrieval only where needed, which controls cost and latency. In clinical or legal reading aids, the system can show only verbatim, high-confidence answers and otherwise say "not found in the documents". And study tools can highlight the exact sentence behind each answer so students learn to verify.`);

// ================================================================== 17. engineering
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo" });
s.addText("How it was built: tools and engineering", { placeholder: "title" });
const cols = [
  ["Models", ["Qwen2.5-1.5B-Instruct (fp16)", "Llama-3.2-3B-Instruct (4-bit)", "bge-large-en-v1.5 embeddings", "MiniLM cross-encoder reranker", "DeBERTa-v3 NLI model"], HEX.accent4],
  ["Software stack", ["Python 3.14, PyTorch + CUDA", "Hugging Face Transformers", "sentence-transformers, FAISS, rank-bm25", "scikit-learn, SciPy, NumPy", "matplotlib for all figures"], HEX.accent6],
  ["Paper and website", ["LaTeX, IEEE conference format", "Tectonic TeX engine", "HTML, CSS, JavaScript", "SVG + Canvas charts", "Logistic regression in JavaScript"], HEX.accent2],
  ["Quality checks", ["41 unit tests (pytest)", "Replay equals the live loop on 100% of questions", "1,246 numbers in the paper checked against result files", "One command rebuilds everything", "Seed 42, every output cached"], HEX.accent1],
];
cols.forEach(([h, items, c], i) => {
  const x = 0.6 + i * 3.08;
  card(s, x, 1.45, 2.9, 5.25, c);
  text(s, h, x + 0.25, 1.65, 2.45, 0.5, { fontSize: 19, bold: true, fontFace: "Cambria", color: c });
  s.addText(items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
    { x: x + 0.25, y: 2.25, w: 2.5, h: 4.3, fontSize: 14, color: C.text1, paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
});
s.addNotes(`This slide summarises the tools. The models are Qwen 2.5 and Llama 3.2 as answer generators, bge-large for dense retrieval, a MiniLM cross-encoder for reranking, and a small DeBERTa NLI model.
The software is Python with PyTorch on CUDA, Hugging Face Transformers, sentence-transformers, FAISS and BM25 for search, scikit-learn and SciPy for the calibrator and statistics, and matplotlib for figures. The paper is written in LaTeX in IEEE format, and the website is plain HTML, CSS and JavaScript.
I paid attention to quality: 41 unit tests, a check that replaying stored answers equals the live loop on every question, and a script that verifies all 1,246 numbers in the paper against the result files. One command, make all, rebuilds every table, figure and the PDF.`);

// ================================================================== 18. conclusion
pres.addSection({ title: "Closing" });
s = pres.addSlide({ masterName: "DARK_CONTENT", sectionTitle: "Closing" });
s.addText("Conclusion", { placeholder: "title" });
const concl = [["Grounded", "A 1-millisecond span check replaces an embedding signal that was worse than chance.", HEX.accent2],
  ["Calibrated", "Seven signals become a real probability: AUROC up in every setting, calibration error 2.6–8.4× lower.", HEX.accent1],
  ["Better answers", "Best-answer selection adds 1.7–2.8 exact-match points; it transfers to a commercial model.", HEX.accent3]];
concl.forEach(([h, b, c], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.8, 3.0, c, { transparency: 70 });
  text(s, h, x + 0.3, 1.75, 3.2, 0.55, { fontSize: 24, bold: true, color: C.background1, fontFace: "Cambria" });
  text(s, b, x + 0.3, 2.45, 3.2, 1.9, { fontSize: 16, color: C.background1 });
});
text(s, "Next steps", 0.6, 4.85, 4, 0.5, { fontSize: 20, bold: true, color: C.background1, fontFace: "Cambria" });
text(s, "Never stop on “unknown” · a stronger generator and a web-scale index · an answer-equivalence metric instead of exact match · query reformulation for the retrieve-more step", 0.6, 5.35, 12.1, 1.0, { fontSize: 16, color: C.background2 });
s.addNotes(`To conclude. G-ABRAG makes the confidence of adaptive retrieval grounded and calibrated.
Grounded: a one-millisecond span check replaces an embedding signal that was worse than chance.
Calibrated: seven signals become a real probability; AUROC improves in every setting and calibration error falls by a factor of 2.6 to 8.4.
Better answers: best-answer selection adds 1.7 to 2.8 exact-match points, and the method transfers to a commercial model.
As next steps I would never stop on "unknown", test a stronger generator and a web-scale index, use an answer-equivalence metric, and add query reformulation.`);

// ================================================================== 19. thank you
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Closing" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions and live demo", { placeholder: "body" });
text(s, "Paper · paper/gabrag.pdf      Code · g-abrag/      Website · python -m http.server 8765 --directory web", 0.8, 5.55, 11.7, 0.45, { fontSize: 15, color: C.background2 });
text(s, "Vishal Bharathi G · IIIT Sri City", 0.8, 6.05, 11.7, 0.4, { fontSize: 15, bold: true, color: C.background1 });
s.addNotes(`Thank you. I am happy to take questions, and I can show any part live: the website, the terminal demo on a new question, or the code and tests.`);

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
});
