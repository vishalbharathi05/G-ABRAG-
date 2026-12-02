// Builds G-ABRAG_Evaluation.pptx: the 10-15 minute evaluation deck (18 slides, timed speaker notes).
// Every number comes from the project's result files (results/summary.md, results/stats.json,
// results/runs/*.jsonl); the same numbers are in the older deck and in the paper.
// Run:  NODE_PATH=<dir with pptxgenjs> SKILL_DIR=<pptx skill dir> node build_eval_deck.js
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const ROOT = "E:/python project/additional_project/g-abrag";
const FIG = ROOT + "/paper/figures/";
const ASSET = ROOT + "/presentation/assets/";
const OUT = ROOT + "/presentation/G-ABRAG_Evaluation.pptx";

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
const SOFT = "C9C5E0"; // secondary text on dark slides

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "G-ABRAG: Grounded and Calibrated Confidence for Adaptive Budgeted RAG (evaluation)";
pres.author = "Vishal Bharathi G";
pres.company = "IIIT Sri City";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
const STRIPE = [HEX.accent1, HEX.accent2, HEX.accent3, HEX.accent4, HEX.accent5, HEX.accent6];
const stripe = STRIPE.map((c, i) => ({ rect: { x: i * (13.333 / 6), y: 0, w: 13.333 / 6 + 0.01, h: 0.07, fill: { color: c }, line: { color: c, width: 0 } } }));

pres.defineSlideMaster({
  title: "DARK_TITLE",
  background: { color: C.text1 },
  objects: [
    ...stripe,
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.85, w: 11.7, h: 1.5, fontSize: 66, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.45, w: 11.0, h: 1.1, fontSize: 22, color: C.background2, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    ...stripe,
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.5, w: 12.1, h: 0.8, fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "G-ABRAG · Vishal Bharathi G · IIIT Sri City", options: { x: 0.6, y: 7.02, w: 6, h: 0.3, fontSize: 10, color: C.text2 } } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK_CONTENT",
  background: { color: C.text1 },
  objects: [
    ...stripe,
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.5, w: 12.1, h: 0.8, fontSize: 32, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: C.background2, align: "right" },
});

// ------------------------------------------------------------------ helpers
let n = 0;
const nm = s => `${s}-${++n}`;
function card(slide, x, y, w, h, tint, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: opts.r ?? 0.12, objectName: nm("card"),
    fill: { color: tint, transparency: opts.transparency ?? 86 }, line: { color: opts.line ?? tint, transparency: opts.line ? 0 : 100, width: opts.lineW ?? 1 },
  });
}
function badge(slide, x, y, label, color, size = 0.62) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: size, h: size, fill: { color }, line: { color, transparency: 100 }, objectName: nm("badge") });
  slide.addText(label, { x, y, w: size, h: size, fontSize: size > 0.6 ? 20 : 15, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: nm("badgeText") });
}
function text(slide, s, x, y, w, h, o = {}) {
  slide.addText(s, { x, y, w, h, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: nm("text"), ...o });
}
function stat(slide, x, y, w, big, label, color, dark = false) {
  text(slide, big, x, y, w, 0.85, { fontSize: 40, bold: true, color, fontFace: "Cambria" });
  text(slide, label, x, y + 0.88, w, 0.7, { fontSize: 13, color: dark ? SOFT : C.text2 });
}
// Section tracker (top right) + kicker (top left, above the title).
const SECTIONS = ["Problem", "Method", "Setup", "Results", "Demo"];
function kicker(slide, label, color, sec = -1, dark = false) {
  text(slide, label.toUpperCase(), 0.6, 0.2, 7.0, 0.3, { fontSize: 12, bold: true, color, charSpacing: 2 });
  if (sec < 0) return;
  SECTIONS.forEach((t, i) => {
    const x = 7.9 + i * 0.96, on = i === sec;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 0.2, w: 0.88, h: 0.28, rectRadius: 0.14, objectName: nm("tab"),
      fill: { color: on ? color : (dark ? "FFFFFF" : HEX.dk1), transparency: on ? 0 : 92 }, line: { color: "FFFFFF", transparency: 100 } });
    text(slide, t, x, 0.2, 0.88, 0.28, { fontSize: 10, bold: on, align: "center", valign: "middle", color: on ? "FFFFFF" : (dark ? SOFT : HEX.dk2) });
  });
}
const chartBase = (extra = {}) => ({
  catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: HEX.dk1,
  valGridLine: { color: "E3E0EE", size: 0.75 }, catGridLine: { style: "none" },
  legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.dk2, titleFontFace: "+mn-lt", titleColor: HEX.dk1, titleFontSize: 14,
  ...extra,
});
const notes = (s, sec, body) => s.addNotes(`[${sec}]\n${body}`);

// ================================================================== 1. title
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Opening" });
[["00A37A", 0.8], ["F5A400", 1.25], ["E23A86", 1.7], ["6D4DFF", 2.15]].forEach(([c, x]) =>
  s.addShape(pres.shapes.OVAL, { x, y: 1.2, w: 0.32, h: 0.32, fill: { color: c }, line: { color: c, transparency: 100 }, objectName: nm("dot") }));
s.addText("G-ABRAG", { placeholder: "title" });
s.addText("Grounded and Calibrated Confidence for Adaptive Budgeted Retrieval-Augmented Generation", { placeholder: "body" });
text(s, "Know when to stop retrieving.", 0.8, 4.65, 11, 0.6, { fontSize: 26, bold: true, italic: true, color: HEX.accent2, fontFace: "Cambria" });
text(s, "Vishal Bharathi G", 0.8, 5.7, 8, 0.45, { fontSize: 22, bold: true, color: C.background1 });
text(s, "B.Tech Artificial Intelligence and Data Science · Indian Institute of Information Technology Sri City", 0.8, 6.18, 11.5, 0.4, { fontSize: 15, color: SOFT });
notes(s, "0:00 – 0:20 · 20 s", `Good morning, respected professors. I am Vishal Bharathi G.
My project is G-ABRAG: Grounded and Calibrated Confidence for Adaptive Budgeted Retrieval-Augmented Generation.
In simple words, it is a question-answering system that knows when to trust its own answer.
Let me start with one real question from my test set.
[Click]`);

// ================================================================== 2. hook
s = pres.addSlide({ masterName: "DARK_CONTENT", sectionTitle: "Opening" });
kicker(s, "A real test question", HEX.accent2);
s.addText("One question, two systems", { placeholder: "title" });
card(s, 0.6, 1.45, 12.1, 1.0, "FFFFFF", { transparency: 90 });
text(s, "“Ralph Hefferline was a psychology professor at a university that is located in what city?”", 0.9, 1.5, 8.9, 0.9, { fontSize: 19, bold: true, color: C.background1, valign: "middle" });
text(s, "CORRECT ANSWER", 10.05, 1.62, 2.5, 0.3, { fontSize: 11, bold: true, color: SOFT, charSpacing: 1 });
text(s, "New York City", 10.05, 1.9, 2.6, 0.45, { fontSize: 21, bold: true, color: HEX.accent1, fontFace: "Cambria" });
// left lane: baseline
card(s, 0.6, 2.65, 5.95, 3.55, HEX.accent5, { transparency: 80 });
text(s, "Hand-weighted baseline", 0.9, 2.8, 5.4, 0.45, { fontSize: 20, bold: true, color: "FF8A5C", fontFace: "Cambria" });
text(s, "ROUND 1 · 5 PASSAGES", 0.9, 3.3, 5.4, 0.3, { fontSize: 11, bold: true, color: SOFT, charSpacing: 1 });
text(s, "“…a university that is located in Kansas City, Missouri.”", 0.9, 3.6, 5.4, 0.7, { fontSize: 16, color: C.background1 });
text(s, "0.71", 0.9, 4.3, 1.7, 0.8, { fontSize: 44, bold: true, color: "FF8A5C", fontFace: "Cambria", valign: "middle" });
text(s, "confidence score\n≥ 0.60 threshold → STOP", 2.6, 4.38, 3.7, 0.7, { fontSize: 15, color: C.background1, valign: "middle" });
text(s, "Its embedding “grounding” signal said 0.88: the wrong answer looked grounded.", 0.9, 5.12, 5.4, 0.45, { fontSize: 12.5, italic: true, color: SOFT });
card(s, 0.9, 5.62, 5.35, 0.42, HEX.accent5, { transparency: 0, r: 0.21 });
text(s, "✗  Returns a wrong answer after 1 round", 0.9, 5.62, 5.35, 0.42, { fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
// right lane: G-ABRAG
card(s, 6.75, 2.65, 5.95, 3.55, HEX.accent1, { transparency: 78 });
text(s, "G-ABRAG", 7.05, 2.8, 5.4, 0.45, { fontSize: 20, bold: true, color: "3FD6A6", fontFace: "Cambria" });
text(s, "ROUND 1 · 5 PASSAGES", 7.05, 3.3, 5.4, 0.3, { fontSize: 11, bold: true, color: SOFT, charSpacing: 1 });
text(s, "Same answer, but it is not written in the evidence", 7.05, 3.58, 5.4, 0.35, { fontSize: 15, color: C.background1 });
text(s, "p(correct) = 0.015  →  read 5 more passages", 7.05, 3.93, 5.4, 0.35, { fontSize: 15, bold: true, color: "FFC940" });
text(s, "ROUND 2 · 10 PASSAGES", 7.05, 4.42, 5.4, 0.3, { fontSize: 11, bold: true, color: SOFT, charSpacing: 1 });
text(s, "“New York City”, written word for word in the evidence", 7.05, 4.7, 5.4, 0.35, { fontSize: 15, color: C.background1 });
text(s, "p(correct) = 0.39  →  stop", 7.05, 5.05, 5.4, 0.35, { fontSize: 15, bold: true, color: "3FD6A6" });
card(s, 7.05, 5.62, 5.35, 0.42, HEX.accent1, { transparency: 0, r: 0.21 });
text(s, "✓  Returns the right answer after 2 rounds", 7.05, 5.62, 5.35, 0.42, { fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
text(s, "Same model · same passages · same first answer. Only the confidence number differs, and that number is my project.", 0.6, 6.38, 12.1, 0.5, { fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
notes(s, "0:20 – 1:15 · 55 s", `The question is: Ralph Hefferline was a psychology professor at a university located in which city? The correct answer is New York City.
[Point left] On the left is the standard system. It reads five passages and answers "Kansas City, Missouri". Its confidence score is 0.71, above its threshold of 0.6, so it stops, and it returns a wrong answer. Its embedding signal even rated this wrong answer 0.88 for grounding.
[Point right] On the right is my system, G-ABRAG. Same model, same passages, same first answer. But G-ABRAG checks whether that answer is actually written in the evidence. It is not. So its probability of being correct is only about one and a half percent, and it reads five more passages. Now the answer is "New York City", written word for word in the evidence. The probability rises to 0.39, it stops, and it is right.
[Pause] The only thing that changed is the confidence number. That number is my project.
[Click]`);

// ================================================================== 3. problem
pres.addSection({ title: "Problem" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
kicker(s, "Background", HEX.accent6, 0);
s.addText("Adaptive retrieval rests on one number", { placeholder: "title" });
const prob = [
  ["RAG", "The model first searches a document collection, then answers from the passages it found.", HEX.accent6, "1"],
  ["Fixed K fails", "Easy questions need 5 passages; hard ones need more. Always reading 15 triples the cost and can confuse a small model.", HEX.accent5, "2"],
  ["Adaptive loop", "Read 5 passages, check the answer, read 5 more only when unsure: K = 5 → 10 → 15, at most three rounds.", HEX.accent1, "3"],
];
prob.forEach(([h, b, c, k], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.6, 3.8, 3.55, c);
  badge(s, x + 0.3, 1.9, k, c);
  text(s, h, x + 0.3, 2.7, 3.2, 0.5, { fontSize: 22, bold: true, fontFace: "Cambria" });
  text(s, b, x + 0.3, 3.25, 3.2, 1.8, { fontSize: 17, color: C.text2 });
});
card(s, 0.6, 5.45, 12.1, 1.25, HEX.dk1, { transparency: 0 });
text(s, "Every “stop” or “read more” decision is made by one confidence score. If that score is wrong, the loop stops on wrong answers, or keeps reading when it was already right.", 0.95, 5.55, 11.4, 1.05, { fontSize: 18, bold: true, color: C.background1, valign: "middle" });
notes(s, "1:15 – 1:55 · 40 s", `Some background. Retrieval-augmented generation, or RAG, means the model first searches a document collection and then answers using the passages it found.
Reading a fixed number of passages is wasteful for easy questions and not enough for hard ones. So adaptive retrieval reads five passages, checks, and reads five more only when it is unsure: five, ten, fifteen, at most three rounds.
But every stop-or-continue decision rests on one confidence score. If that score is wrong, the system stops on wrong answers, as we just saw, or keeps reading when it was already right.
[Click]`);

// ================================================================== 4. what is broken
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
kicker(s, "What I found", HEX.accent5, 0);
s.addText("Why the usual confidence score fails", { placeholder: "title" });
const broken = [
  ["0.35", "AUROC of the embedding “grounding” signal on a commercial model: worse than a coin flip (0.5)", HEX.accent5, "It compares a two-word answer with whole hundred-word passages"],
  ["0.7 · 0.05 · 0.25", "hand-set weights, plus a hand-set stop threshold of 0.6", HEX.accent4, "Nobody re-checks these numbers for a new model or dataset"],
  ["0.30", "calibration error: a score of 0.7 does not mean 70% of answers are right", HEX.accent3, "So “stop at 0.6” has no precise meaning"],
];
broken.forEach(([big, lab, c, why], i) => {
  const y = 1.6 + i * 1.72;
  card(s, 0.6, y, 12.1, 1.5, c);
  text(s, big, 0.95, y + 0.2, 3.6, 1.0, { fontSize: 36, bold: true, color: c, fontFace: "Cambria", valign: "middle" });
  text(s, lab, 4.6, y + 0.22, 7.8, 0.6, { fontSize: 17, bold: true });
  text(s, why, 4.6, y + 0.85, 7.8, 0.5, { fontSize: 15, color: C.text2 });
});
notes(s, "1:55 – 2:40 · 45 s", `The standard score adds three signals with hand-set weights: the model's token certainty, an embedding similarity between the answer and the evidence, and the spread of the reranker scores. I found three problems.
First, the embedding signal compares a two-word answer with hundred-word passages. On a commercial model's public traces its AUROC is 0.35, worse than tossing a coin.
Second, the weights 0.7, 0.05 and 0.25 and the threshold 0.6 are chosen by hand, and nobody re-checks them for a new model.
Third, the score is not a probability. Its calibration error is as high as 0.30, so "stop at 0.6" has no precise meaning.
[Click]`);

// ================================================================== 5. at a glance
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
kicker(s, "My method", HEX.accent1, 1);
s.addText("G-ABRAG: three ideas plugged into the loop", { placeholder: "title" });
s.addImage({ path: ASSET + "web_pipe.png", x: 0.6, y: 1.5, w: 12.1, h: 12.1 * 288 / 1200, objectName: nm("pipeline"), altText: "G-ABRAG loop: question, retrieve, evidence, LLM answer, ground, certainty and spread, calibrate, decide" });
const ideas = [["1", "Ground the answer", "Is the answer written in the evidence, at its own length?", HEX.accent2],
  ["2", "Calibrate", "Seven signals → one real probability of being right", HEX.accent1],
  ["3", "Best answer", "Return the most trustworthy answer seen, not the last", HEX.accent3]];
ideas.forEach(([k, h, b, c], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 4.6, 3.8, 1.65, c);
  badge(s, x + 0.25, 4.82, k, c, 0.55);
  text(s, h, x + 0.95, 4.82, 2.7, 0.5, { fontSize: 19, bold: true, fontFace: "Cambria" });
  text(s, b, x + 0.95, 5.32, 2.7, 0.85, { fontSize: 14, color: C.text2 });
});
text(s, "Retriever and language model unchanged · nothing is retrained · works with any model", 0.6, 6.45, 12.1, 0.4, { fontSize: 15, italic: true, color: C.text2, align: "center" });
notes(s, "2:40 – 3:15 · 35 s", `This is my system. The retriever, which is BM25 plus dense search followed by a cross-encoder reranker, and the language model stay exactly the same.
I add three ideas. One: ground the answer, meaning check whether it is written in the evidence. Two: calibrate, meaning combine seven signals into a real probability of being correct. Three: best answer, meaning across the rounds, return the most trustworthy answer, not just the last one.
Nothing is retrained, so this works with any model.
[Click]`);

// ================================================================== 6. idea 1
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
kicker(s, "Idea 1 of 3", HEX.accent2, 1);
s.addText("Find the answer inside the evidence", { placeholder: "title" });
card(s, 0.6, 1.55, 5.7, 5.15, HEX.accent2);
text(s, "Lexical grounding g_lex", 0.95, 1.78, 5.1, 0.5, { fontSize: 22, bold: true, fontFace: "Cambria" });
s.addText([
  { text: "Normalise the answer (lower-case, no punctuation or articles)", options: { bullet: true, breakLine: true } },
  { text: "Slide a window of the answer's length (+2 words) over every passage", options: { bullet: true, breakLine: true } },
  { text: "Score = best word-overlap F1 between answer and window", options: { bullet: true, breakLine: true } },
  { text: "Plus a yes/no flag: does the answer appear verbatim?", options: { bullet: true, breakLine: true } },
  { text: "About 1 millisecond, no extra model", options: { bullet: true } },
], { x: 0.95, y: 2.38, w: 5.1, h: 2.8, fontSize: 16, color: C.text1, paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
text(s, "Optional: an NLI model checks entailment (g_nli). S₂* = ½ g_lex + ½ g_nli", 0.95, 5.5, 5.1, 0.9, { fontSize: 14, color: C.text2, italic: true });
text(s, "Real test question: “What was left in Pandora's Box after all the evil escaped?”", 6.7, 1.58, 6.0, 0.75, { fontSize: 16, bold: true });
card(s, 6.7, 2.42, 6.0, 1.72, HEX.accent5);
text(s, "Round 1 answer", 6.95, 2.57, 3, 0.35, { fontSize: 12, bold: true, color: HEX.accent5 });
text(s, "“Only Hope was left in Pandora's Box after all the evil escaped.”", 6.95, 2.92, 5.5, 0.7, { fontSize: 16 });
text(s, "g_lex 0.36 · not a span of the evidence · exact match ✗", 6.95, 3.65, 5.5, 0.4, { fontSize: 13, color: C.text2 });
card(s, 6.7, 4.3, 6.0, 1.72, HEX.accent1);
text(s, "Round 3 answer", 6.95, 4.45, 3, 0.35, { fontSize: 12, bold: true, color: HEX.accent1 });
s.addText([{ text: "“…all the evils flew out, leaving only \"", options: {} }, { text: "Hope", options: { bold: true, highlight: "F5D27A" } }, { text: "\" inside…”  →  answer: Hope", options: {} }],
  { x: 6.95, y: 4.8, w: 5.5, h: 0.6, fontSize: 16, color: C.text1, margin: 0, isTextBox: true, objectName: nm("hl") });
text(s, "g_lex 1.00 · verbatim span · exact match ✓", 6.95, 5.52, 5.5, 0.4, { fontSize: 13, color: C.text2 });
text(s, "The old embedding score could not tell these two apart.", 6.7, 6.22, 6.0, 0.45, { fontSize: 14, italic: true, color: C.text2 });
notes(s, "3:15 – 4:00 · 45 s", `Idea one is grounding. I normalise the answer, slide a window of about the answer's own length over every passage, and take the best word-overlap F1 score. That is g_lex. I also keep a yes-or-no flag for an exact verbatim match. It costs about one millisecond and needs no extra model.
A real example: asked what was left in Pandora's box, the model first answered with a whole sentence. That is not a span of the evidence, so g_lex is only 0.36, and it fails exact match. Later it answered "Hope", which is written verbatim in the passage: g_lex is 1.0, and it is correct.
I also tried an NLI entailment model as a second check. It did not help, as I will show.
[Click]`);

// ================================================================== 7. idea 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
kicker(s, "Idea 2 of 3", HEX.accent1, 1);
s.addText("Seven signals, one calibrated probability", { placeholder: "title" });
const feats = [["S₁", "token certainty", HEX.accent4], ["S₂*", "grounding", HEX.accent1], ["S₃", "reranker spread", HEX.accent6], ["g_lex", "span match", HEX.accent2],
  ["g_nli", "entailment", HEX.accent3], ["exact", "verbatim flag", "6AA800"], ["K", "passages read", HEX.dk2]];
feats.forEach(([a, b, c], i) => {
  const x = 0.6 + (i % 4) * 1.55, y = 1.6 + Math.floor(i / 4) * 1.2;
  card(s, x, y, 1.42, 1.05, c, { transparency: 80 });
  text(s, a, x, y + 0.12, 1.42, 0.45, { fontSize: 20, bold: true, color: c, align: "center", fontFace: "Cambria" });
  text(s, b, x, y + 0.6, 1.42, 0.35, { fontSize: 12, color: C.text2, align: "center" });
});
card(s, 0.6, 4.15, 6.1, 1.25, HEX.dk1, { transparency: 0 });
text(s, "p(correct) = σ( b + Σ wⱼ · standardised xⱼ )", 0.85, 4.3, 5.7, 0.55, { fontSize: 20, bold: true, color: C.background1, fontFace: "Cambria" });
text(s, "L2-regularised logistic regression · 7 weights + bias · readable", 0.85, 4.87, 5.7, 0.4, { fontSize: 14, color: SOFT });
text(s, "The language model is never trained. Only this small calibrator is fitted.", 0.6, 5.65, 6.1, 0.8, { fontSize: 15, color: C.text2, italic: true });
text(s, "Leakage-free protocol", 7.2, 1.6, 5.5, 0.5, { fontSize: 22, bold: true, fontFace: "Cambria" });
const proto = [["Split by question", "40% dev · 60% test, seed 42; a question never sits on both sides"],
  ["Fit on dev only", "regularisation chosen by 5-fold CV grouped by question"],
  ["Choose τ on dev", "on cross-fitted predictions, at the baseline's retrieval cost"],
  ["Freeze, then test", "weights and τ fixed before any test question is used"]];
proto.forEach(([h, b], i) => {
  const y = 2.2 + i * 1.12;
  badge(s, 7.2, y, String(i + 1), HEX.accent1, 0.5);
  text(s, h, 7.9, y - 0.02, 4.8, 0.4, { fontSize: 17, bold: true });
  text(s, b, 7.9, y + 0.4, 4.8, 0.6, { fontSize: 14, color: C.text2 });
});
notes(s, "4:00 – 4:45 · 45 s", `Idea two is calibration. For each round I collect seven signals: token certainty, the grounding score, the reranker spread, the span score, the entailment score, the verbatim flag, and the number of passages read. A logistic regression turns them into one probability that the answer is exactly right. It is just seven weights and a bias, so it is easy to read.
To avoid data leakage, I split by question: 40 percent dev and 60 percent test, with seed 42. The model and its regularisation are fitted only on dev, using grouped cross-validation. The stop threshold is also chosen on dev, at the same retrieval cost as the baseline. Then everything is frozen before the test set is touched.
[Click]`);

// ================================================================== 8. idea 3
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
kicker(s, "Idea 3 of 3", HEX.accent3, 1);
s.addText("Return the best answer, not the last", { placeholder: "title" });
text(s, "Real test question: “In UK currency, how many sides does a twenty pence piece have?”   Correct answer: seven", 0.6, 1.5, 12.1, 0.5, { fontSize: 16, bold: true });
const rounds = [["Round 1 · 5 passages", "seven", "0.09", "0.54", "✓ right", HEX.accent1], ["Round 2 · 10 passages", "“The twenty pence piece has two sides.”", "0.00", "0.58", "✗ wrong", HEX.accent5],
  ["Round 3 · 15 passages", "Two", "0.00", "0.31", "✗ wrong", HEX.accent5]];
rounds.forEach(([h, a, p, hand, ok, c], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 2.15, 3.8, 2.7, c);
  text(s, h, x + 0.3, 2.35, 3.2, 0.4, { fontSize: 14, bold: true, color: c });
  text(s, a, x + 0.3, 2.8, 3.2, 1.2, { fontSize: i === 1 ? 18 : 28, bold: true, fontFace: "Cambria" });
  text(s, `${ok} · p = ${p} · baseline ${hand}`, x + 0.3, 4.2, 3.3, 0.45, { fontSize: 13, color: C.text2 });
});
card(s, 0.6, 5.1, 5.95, 1.6, HEX.accent5);
text(s, "Hand-weighted baseline", 0.9, 5.25, 5.4, 0.4, { fontSize: 16, bold: true, color: HEX.accent5 });
text(s, "never reaches 0.60, reads all three rounds and returns the last answer, “Two” → wrong", 0.9, 5.68, 5.4, 0.9, { fontSize: 15 });
card(s, 6.75, 5.1, 5.95, 1.6, HEX.accent1);
text(s, "G-ABRAG + best answer", 7.05, 5.25, 5.4, 0.4, { fontSize: 16, bold: true, color: HEX.accent1 });
text(s, "also reads all three rounds, but returns the answer with the highest p: “seven” from round 1 → right", 7.05, 5.68, 5.4, 0.9, { fontSize: 15 });
notes(s, "4:45 – 5:25 · 40 s", `Idea three uses the probability a second time. Because probabilities from different rounds can be compared, I can keep the best answer.
A real test question: how many sides does a twenty pence coin have? With five passages the model says "seven", which is correct. With more passages it gets confused and says "two". Neither system stops early. The baseline returns its last answer, "Two", which is wrong. G-ABRAG returns the answer with the highest probability, "seven" from round one, which is right.
This matters because, for small models, extra passages turn right answers into wrong ones about as often as the other way round.
[Click]`);

// ================================================================== 9. setup
pres.addSection({ title: "Experiments" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments" });
kicker(s, "Experimental setup", HEX.accent4, 2);
s.addText("Real data, two open models, one laptop GPU", { placeholder: "title" });
stat(s, 0.6, 1.6, 2.9, "1,600", "questions: 1,000 HotpotQA (multi-hop) + 600 TriviaQA (factoid)", HEX.accent6);
stat(s, 3.7, 1.6, 2.9, "18,229", "Wikipedia passages in the two pooled search corpora", HEX.accent2);
stat(s, 6.8, 1.6, 2.9, "10,050", "answers generated by Qwen2.5-1.5B and Llama-3.2-3B", HEX.accent4);
stat(s, 9.9, 1.6, 2.8, "4 GB", "one RTX 3050 laptop GPU · $0 of API cost", HEX.accent3);
card(s, 0.6, 3.7, 6.0, 3.0, HEX.accent1);
text(s, "Protocol", 0.9, 3.88, 5.4, 0.45, { fontSize: 20, bold: true, fontFace: "Cambria" });
s.addText([
  { text: "Test split: 600 HotpotQA + 360 TriviaQA questions", options: { bullet: true, breakLine: true } },
  { text: "Answers at every depth (K = 5, 10, 15) so every policy is evaluated exactly", options: { bullet: true, breakLine: true } },
  { text: "Paired bootstrap (10,000 resamples) and McNemar tests", options: { bullet: true, breakLine: true } },
  { text: "Seed 42 everywhere; all outputs cached", options: { bullet: true } },
], { x: 0.9, y: 4.38, w: 5.5, h: 2.2, fontSize: 15, color: C.text1, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
card(s, 6.8, 3.7, 5.9, 3.0, HEX.accent4);
text(s, "Baseline verified first", 7.1, 3.88, 5.3, 0.45, { fontSize: 20, bold: true, fontFace: "Cambria" });
s.addText([
  { text: "Hand-weighted budgeted loop rebuilt from its public code", options: { bullet: true, breakLine: true } },
  { text: "44 of 44 published headline numbers reproduced exactly from its logs", options: { bullet: true, breakLine: true } },
  { text: "Retrieval recall table reproduced exactly", options: { bullet: true, breakLine: true } },
  { text: "Same retriever, prompt and model for both systems", options: { bullet: true } },
], { x: 7.1, y: 4.38, w: 5.4, h: 2.2, fontSize: 15, color: C.text1, paraSpaceAfter: 6, valign: "top", margin: 0, isTextBox: true, objectName: nm("list") });
notes(s, "5:25 – 6:00 · 35 s", `The experiments use 1,600 questions from HotpotQA, which needs multi-hop reasoning, and TriviaQA, which is factoid, searched over about 18,000 Wikipedia passages. Two open models, Qwen 2.5 with 1.5 billion parameters and Llama 3.2 with 3 billion, generated about ten thousand answers, all on my 4-gigabyte laptop GPU at zero API cost.
Before improving anything, I verified the baseline: I rebuilt it from its public code and reproduced all 44 published headline numbers exactly. Both systems share the same retriever, prompt and model, so the comparison is fair.
[Click]`);

// ================================================================== 10. result 1
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Result 1 of 4 · grounding", HEX.accent1, 3);
s.addText("Grounding beats the old signal everywhere", { placeholder: "title" });
const cats = ["Qwen · Hotpot", "Qwen · Trivia", "Llama · Hotpot", "Llama · Trivia", "Claude · Hotpot", "Claude · Trivia"];
s.addChart(pres.charts.BAR, [
  { name: "Old embedding signal S₂", labels: cats, values: [0.454, 0.510, 0.518, 0.610, 0.351, 0.377] },
  { name: "Our grounding signal S₂*", labels: cats, values: [0.592, 0.640, 0.630, 0.720, 0.621, 0.673] },
], chartBase({
  x: 0.6, y: 1.5, w: 8.3, h: 5.25, barDir: "col", barGapWidthPct: 60,
  chartColors: [HEX.accent5, HEX.accent1], showLegend: true, legendPos: "b",
  valAxisMinVal: 0.3, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
  showTitle: true, title: "AUROC for predicting a correct answer (0.5 = coin flip)", objectName: nm("chart"),
}));
card(s, 9.2, 1.6, 3.5, 5.1, HEX.accent1);
text(s, "+0.27", 9.5, 1.82, 3.0, 0.8, { fontSize: 40, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "and +0.30 AUROC on the commercial model's public traces (0.35 → 0.62, 0.38 → 0.67)", 9.5, 2.65, 2.95, 1.3, { fontSize: 14, color: C.text2 });
text(s, "+0.14 · +0.17", 9.5, 4.05, 3.0, 0.6, { fontSize: 26, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "on our own Qwen test questions, both p < 0.001", 9.5, 4.65, 2.95, 0.7, { fontSize: 14, color: C.text2 });
text(s, "The lexical part g_lex carries the gain; the NLI part stays near chance.", 9.5, 5.5, 2.95, 1.1, { fontSize: 14, italic: true });
notes(s, "6:00 – 6:35 · 35 s", `Result one. AUROC measures how well a signal separates right answers from wrong ones: 0.5 is a coin flip and 1 is perfect.
Orange is the old embedding signal, green is my grounding signal. Mine is higher on all six traces. The biggest jump is on the commercial model: from 0.35, worse than chance, to 0.62 and 0.67. On my own Qwen test questions the gain is 0.14 and 0.17, both with p below 0.001.
[Click]`);

// ================================================================== 11. result 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Result 2 of 4 · calibration", HEX.accent1, 3);
s.addText("The confidence becomes a real probability", { placeholder: "title" });
const sets = ["Qwen · HotpotQA", "Qwen · TriviaQA", "Llama · HotpotQA", "Llama · TriviaQA"];
s.addChart(pres.charts.BAR, [
  { name: "Hand-weighted baseline", labels: sets, values: [0.303, 0.195, 0.275, 0.200] },
  { name: "G-ABRAG", labels: sets, values: [0.036, 0.075, 0.046, 0.069] },
], chartBase({
  x: 0.6, y: 1.5, w: 6.2, h: 5.2, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent5, HEX.accent1],
  showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 0.35, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  showTitle: true, title: "Calibration error (ECE), first-round answers · lower is better", objectName: nm("chart"),
}));
// fig3 is 968 x 692 px (aspect 1.399); it shows all test rounds, the bars show first-round answers.
s.addImage({ path: FIG + "fig3_reliability.png", x: 7.62, y: 1.45, w: 4.55, h: 4.55 * 692 / 968, objectName: nm("rel"), altText: "Reliability diagram" });
text(s, "Reliability on all test rounds (the bars use first-round answers, so ECEs differ slightly)", 7.1, 4.65, 5.6, 0.25, { fontSize: 10.5, italic: true, color: C.text2, align: "center" });
card(s, 7.1, 4.95, 5.6, 1.75, HEX.accent1);
text(s, "AUROC gain in all 4 settings", 7.4, 5.08, 5.0, 0.4, { fontSize: 16, bold: true });
text(s, "+0.056 · +0.029 · +0.019 · +0.017", 7.4, 5.47, 5.0, 0.55, { fontSize: 24, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "all significant (p ≤ 0.042), measured on identical answers", 7.4, 6.07, 5.0, 0.45, { fontSize: 13, color: C.text2 });
notes(s, "6:35 – 7:15 · 40 s", `Result two, calibration. Expected calibration error measures the gap between the confidence and the real accuracy. For the baseline it is between 0.20 and 0.30. G-ABRAG brings it down to between 0.04 and 0.07, that is 2.6 to 8.4 times lower, in all four settings.
On the reliability diagram the green line follows the diagonal: when G-ABRAG says 70 percent, about 70 percent of those answers are right.
AUROC also improves in all four settings, by 0.017 to 0.056, all significant, measured on exactly the same answers, so only the confidence differs.
[Click]`);

// ================================================================== 12. result 3
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Result 3 of 4 · accuracy", HEX.accent1, 3);
s.addText("Better answers with best-answer selection", { placeholder: "title" });
const hdr = o => ({ text: o, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 14, align: "center", valign: "middle" } });
const cell = (o, opt = {}) => ({ text: o, options: { fontSize: 15, align: "center", valign: "middle", color: HEX.dk1, ...opt } });
const rowsT = [
  [hdr("Setting (test questions)"), hdr("Baseline EM"), hdr("G-ABRAG, same cost"), hdr("G-ABRAG + best answer"), hdr("Gain · p-value")],
  [cell("Qwen · HotpotQA (600)", { align: "left" }), cell("39.0"), cell("39.7"), cell("41.0", { bold: true, color: HEX.accent1 }), cell("+2.0 · p = 0.023")],
  [cell("Qwen · TriviaQA (360)", { align: "left" }), cell("49.7"), cell("52.8", { bold: true, color: HEX.accent1 }), cell("51.7"), cell("+3.1 · p < 0.001 (same cost)")],
  [cell("Llama · HotpotQA (600)", { align: "left" }), cell("40.8"), cell("41.8"), cell("43.7", { bold: true, color: HEX.accent1 }), cell("+2.8 · p = 0.006")],
  [cell("Llama · TriviaQA (360)", { align: "left" }), cell("53.6"), cell("53.3"), cell("55.3", { bold: true, color: HEX.accent1 }), cell("+1.7 · p = 0.031")],
];
s.addTable(rowsT, { x: 0.6, y: 1.55, w: 12.1, colW: [3.1, 1.9, 2.3, 2.5, 2.3], rowH: 0.55, border: { type: "solid", pt: 0.75, color: "E3E0EE" }, fill: { color: "FFFFFF" }, objectName: nm("table") });
card(s, 0.6, 4.6, 3.85, 2.1, HEX.accent1);
text(s, "+1.7 to +2.8", 0.85, 4.75, 3.4, 0.7, { fontSize: 30, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "exact-match points over the baseline with best-answer selection, in all 4 settings", 0.85, 5.45, 3.4, 1.2, { fontSize: 14, color: C.text2 });
card(s, 4.65, 4.6, 3.85, 2.1, HEX.accent6);
text(s, "51% fewer tokens", 4.9, 4.75, 3.4, 0.7, { fontSize: 28, bold: true, color: HEX.accent6, fontFace: "Cambria" });
text(s, "than always reading 15 passages (1,074 vs 2,193 per question, Qwen · HotpotQA), with equal or better accuracy", 4.9, 5.45, 3.4, 1.2, { fontSize: 14, color: C.text2 });
card(s, 8.7, 4.6, 4.0, 2.1, HEX.accent3);
text(s, "Honest note", 8.95, 4.75, 3.5, 0.45, { fontSize: 18, bold: true, color: HEX.accent3 });
text(s, "At exactly the same cost the gain is significant in 1 of 4 settings; best-answer uses 0.18–0.94 more rounds.", 8.95, 5.25, 3.5, 1.4, { fontSize: 14, color: C.text2 });
notes(s, "7:15 – 7:55 · 40 s", `Result three, accuracy. With best-answer selection, G-ABRAG beats the baseline in all four settings, by 1.7 to 2.8 exact-match points, significant in three of four. On TriviaQA with Qwen, even at exactly the same retrieval cost, it gains 3.1 points with p below 0.001. And compared with always reading fifteen passages, it uses about half the tokens.
I want to be honest here: at exactly matched cost the gain is significant in only one of four settings, and best-answer selection reads a little more. The paper says so openly.
[Click]`);

// ================================================================== 13. transfer + what it learned
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Result 4 of 4 · generalisation", HEX.accent1, 3);
s.addText("It transfers to a commercial model", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Hand-weighted score", labels: ["Claude Haiku · HotpotQA", "Claude Haiku · TriviaQA"], values: [0.751, 0.733] },
  { name: "G-ABRAG (cross-fitted)", labels: ["Claude Haiku · HotpotQA", "Claude Haiku · TriviaQA"], values: [0.845, 0.872] },
], chartBase({
  x: 0.6, y: 1.5, w: 6.5, h: 5.2, barDir: "col", barGapWidthPct: 70, chartColors: [HEX.accent5, HEX.accent1],
  showLegend: true, legendPos: "b", valAxisMinVal: 0.5, valAxisMaxVal: 0.95, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  showTitle: true, title: "AUROC of the confidence on the returned answers (200 questions each)", objectName: nm("chart"),
}));
card(s, 7.4, 1.6, 5.3, 1.55, HEX.accent1);
text(s, "+0.095 · +0.139", 7.7, 1.72, 4.8, 0.65, { fontSize: 30, bold: true, color: HEX.accent1, fontFace: "Cambria" });
text(s, "AUROC on HotpotQA (p = 0.004) and TriviaQA (p < 0.001)", 7.7, 2.4, 4.8, 0.6, { fontSize: 14, color: C.text2 });
card(s, 7.4, 3.3, 5.3, 1.45, HEX.accent3);
text(s, "0.33 → 0.04", 7.7, 3.42, 4.8, 0.65, { fontSize: 30, bold: true, color: HEX.accent3, fontFace: "Cambria" });
text(s, "calibration error on HotpotQA", 7.7, 4.1, 4.8, 0.5, { fontSize: 14, color: C.text2 });
card(s, 7.4, 4.9, 5.3, 1.8, HEX.accent4);
text(s, "What it learned · NLI not needed", 7.7, 5.02, 4.8, 0.4, { fontSize: 16, bold: true });
text(s, "The verbatim flag and token certainty carry the model. NLI gets almost zero weight: removing it changes no metric but saves 45–193 ms per round (g_lex ≈ 1 ms).", 7.7, 5.42, 4.85, 1.2, { fontSize: 13, color: C.text2 });
notes(s, "7:55 – 8:30 · 35 s", `Does it generalise? Per-question traces of a commercial model, Claude Haiku, are public. Applying G-ABRAG's signals and calibrator with cross-fitting, AUROC rises from 0.751 to 0.845 on HotpotQA and from 0.733 to 0.872 on TriviaQA, and calibration error falls from 0.33 to 0.04.
Because the calibrator is small, I can read what it learned: the verbatim match and the token certainty carry the decision. The NLI model adds nothing, removing it changes no metric, yet it costs 45 to 193 milliseconds per round. So I recommend the lexical-only version.
[Click]`);

// ================================================================== 14. limits
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
kicker(s, "Honest limits", HEX.accent3, 3);
s.addText("What did not work, and what I learned", { placeholder: "title" });
const lim = [
  ["Equal-cost accuracy", "Significant in only 1 of 4 settings. Small models gain little from extra passages: answers flip right→wrong about as often as wrong→right.", HEX.accent5],
  ["Verbatim distractors", "5 of 20 hand-inspected cases were wrong answers copied exactly from a distractor passage. No lexical check can catch these.", HEX.accent4],
  ["Stopping on “unknown”", "In 2 of 20 cases the loop stopped on an abstention because the cost-matched threshold is low. Easy fix: never stop on “unknown”.", HEX.accent6],
  ["Exact-match metric", "Verbose but correct answers count as wrong, which shapes what the calibrator learns. An answer-equivalence metric is future work.", HEX.accent3],
];
lim.forEach(([h, b, c], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.6 + Math.floor(i / 2) * 2.6;
  card(s, x, y, 5.95, 2.4, c);
  badge(s, x + 0.3, y + 0.3, "!", c, 0.5);
  text(s, h, x + 1.0, y + 0.3, 4.7, 0.5, { fontSize: 19, bold: true, fontFace: "Cambria" });
  text(s, b, x + 1.0, y + 0.9, 4.7, 1.4, { fontSize: 15, color: C.text2 });
});
notes(s, "8:30 – 9:05 · 35 s", `Now, what did not work. First, equal-cost accuracy: the gain is significant in only one of four settings, because small models gain little from extra passages. Second, I hand-checked 20 disagreements: five were wrong answers copied verbatim from a distractor passage, and no lexical check can catch those. Third, twice the loop stopped on "unknown", which has an easy fix. And exact match marks long but correct answers as wrong.
Reporting these is part of doing the research honestly.
[Click]`);

// ================================================================== 15. demo
pres.addSection({ title: "Demo" });
s = pres.addSlide({ masterName: "DARK_CONTENT", sectionTitle: "Demo" });
kicker(s, "Live demo", HEX.accent2, 4, true);
s.addText("See it working: website and terminal", { placeholder: "title" });
// equal heights: h * (1585/840 + 1200/860) + 0.3 gap = 12.1
const SH = (12.1 - 0.3) / (1585 / 840 + 1200 / 860), HW = SH * 1585 / 840;
s.addImage({ path: ASSET + "web_hero.png", x: 0.6, y: 1.55, w: HW, h: SH, objectName: nm("shot"), altText: "Website hero: swarm of 600 real test answers" });
s.addImage({ path: ASSET + "web_demo.png", x: 0.9 + HW, y: 1.55, w: 12.1 - 0.3 - HW, h: SH, objectName: nm("shot"), altText: "Website live demo: the Ralph Hefferline question, round 1" });
text(s, "600 real test answers as dots: switch from the baseline score to G-ABRAG's probability", 0.6, 1.65 + SH, HW, 0.5, { fontSize: 13, color: SOFT });
text(s, "The hook question, round by round: gauges, signals and why G-ABRAG says “read more”", 0.9 + HW, 1.65 + SH, 12.1 - 0.3 - HW, 0.5, { fontSize: 13, color: SOFT });
card(s, 0.6, 6.0, 12.1, 0.85, "FFFFFF", { transparency: 90 });
text(s, [
  { text: "Website  ", options: { bold: true, color: HEX.accent2, fontFace: "Calibri" } },
  { text: "localhost:8765 → “Presenter tour”", options: { breakLine: true } },
  { text: "Terminal  ", options: { bold: true, color: HEX.accent2, fontFace: "Calibri" } },
  { text: "python scripts\\demo_live.py --sample 29      (or any new question in quotes, run live on the GPU)" },
], 0.9, 6.07, 11.6, 0.72, { fontSize: 14, color: C.background1, fontFace: "Consolas", valign: "middle" });
notes(s, "9:05 – 9:35 · 30 s, then demo 9:35 – 12:05 · about 2½ min", `Now let me show it working. I built an interactive website on top of the real results: every dot, chart and question comes from my result files. I also have a terminal demo that runs the full pipeline on the GPU.
[Switch to the browser, which is already open at localhost:8765. Press "Presenter tour". See SPEECH_EVALUATION.md for what to say at each tour step.]
[Short on time? Show only the swarm switch and the Ralph Hefferline round-by-round demo, then come back.]`);

// ================================================================== 16. impact + engineering
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo" });
kicker(s, "Why it matters", HEX.accent6, 4);
s.addText("Useful in practice, and built to be checked", { placeholder: "title" });
const apps = [["Support assistants", "answer when p(correct) is high; hand the rest to a person, with the grounding sentence attached", HEX.accent1],
  ["Enterprise search", "stop after 5 passages on easy questions; spend extra retrieval only where it is needed", HEX.accent6],
  ["Clinical and legal aids", "show only verbatim, high-confidence answers; otherwise say “not found in the documents”", HEX.accent3],
  ["Study tools", "highlight the exact sentence behind each answer, so students verify instead of trusting", HEX.accent2]];
apps.forEach(([h, b, c], i) => {
  const y = 1.6 + i * 1.3;
  card(s, 0.6, y, 7.3, 1.15, c);
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: y + 0.18, w: 0.08, h: 0.79, fill: { color: c }, line: { color: c, width: 0 }, objectName: nm("bar") });
  text(s, h, 0.95, y + 0.14, 6.7, 0.4, { fontSize: 18, bold: true, fontFace: "Cambria" });
  text(s, b, 0.95, y + 0.55, 6.75, 0.55, { fontSize: 14, color: C.text2 });
});
card(s, 8.2, 1.6, 4.5, 5.05, HEX.dk1, { transparency: 0 });
text(s, "Built to be checked", 8.5, 1.8, 4.0, 0.45, { fontSize: 20, bold: true, color: C.background1, fontFace: "Cambria" });
const qa = [["41", "unit tests pass"], ["1,246", "numbers in the paper checked against result files"], ["44 / 44", "baseline numbers reproduced"], ["1", "command rebuilds tables, figures and PDF"]];
qa.forEach(([b, l], i) => {
  const y = 2.4 + i * 1.03;
  text(s, b, 8.5, y, 1.75, 0.6, { fontSize: 28, bold: true, color: STRIPE[i], fontFace: "Cambria", valign: "middle" });
  text(s, l, 10.25, y, 2.3, 0.6, { fontSize: 13, color: SOFT, valign: "middle" });
});
notes(s, "12:05 – 12:35 · 30 s", `Why does this matter? A calibrated probability is something a product can act on. A support assistant can answer when the probability is high and hand the rest to a person. Enterprise search can stop early on easy questions and save cost. Clinical or legal tools can show only verbatim, high-confidence answers.
And the work is built to be checked: 41 unit tests, all 1,246 numbers in the paper verified automatically against the result files, the baseline reproduced 44 out of 44, and one command rebuilds everything.
[Click]`);

// ================================================================== 17. conclusion
pres.addSection({ title: "Closing" });
s = pres.addSlide({ masterName: "DARK_CONTENT", sectionTitle: "Closing" });
kicker(s, "Conclusion", HEX.accent2);
s.addText("G-ABRAG knows when to trust its answer", { placeholder: "title" });
const concl = [["Grounded", "A 1-millisecond span check replaces an embedding signal that was worse than chance.", HEX.accent2],
  ["Calibrated", "Seven signals become a real probability: AUROC up in every setting, calibration error 2.6–8.4× lower.", HEX.accent1],
  ["Better answers", "Best-answer selection adds 1.7–2.8 exact-match points; it transfers to a commercial model.", HEX.accent3]];
concl.forEach(([h, b, c], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.6, 3.8, 2.55, c, { transparency: 70 });
  text(s, h, x + 0.3, 1.82, 3.2, 0.55, { fontSize: 24, bold: true, color: C.background1, fontFace: "Cambria" });
  text(s, b, x + 0.3, 2.5, 3.2, 1.55, { fontSize: 17, color: C.background1 });
});
text(s, "Next steps", 0.6, 4.45, 4, 0.45, { fontSize: 20, bold: true, color: C.background1, fontFace: "Cambria" });
text(s, "Never stop on “unknown” · a stronger generator and a web-scale index · an answer-equivalence metric instead of exact match · query reformulation for the retrieve-more step", 0.6, 4.92, 12.1, 0.8, { fontSize: 16, color: SOFT });
card(s, 0.6, 5.9, 12.1, 0.8, "FFFFFF", { transparency: 90 });
text(s, [
  { text: "Delivered  ", options: { bold: true, color: HEX.accent2 } },
  { text: "IEEE-format paper (6 pages + references)  ·  reproducible code with 41 tests  ·  interactive website  ·  live terminal demo" },
], 0.9, 5.9, 11.6, 0.8, { fontSize: 15, color: C.background1, valign: "middle" });
notes(s, "12:35 – 13:05 · 30 s", `To conclude. Grounded: a one-millisecond span check replaces an embedding signal that was worse than chance. Calibrated: seven signals become a real probability, AUROC goes up in every setting and calibration error is 2.6 to 8.4 times lower. Better answers: 1.7 to 2.8 exact-match points, and it transfers to a commercial model.
Next, I would never stop on "unknown", try stronger models and a web-scale index, and use an answer-equivalence metric.
[Click]`);

// ================================================================== 18. thank you
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Closing" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions? I can show any part live: the website, a new question in the terminal, or the code and tests.", { placeholder: "body" });
text(s, "Know when to stop retrieving.", 0.8, 4.65, 11, 0.6, { fontSize: 26, bold: true, italic: true, color: HEX.accent2, fontFace: "Cambria" });
text(s, "Paper · paper/gabrag.pdf      Website · web/index.html      Terminal demo · scripts/demo_live.py", 0.8, 5.7, 11.7, 0.45, { fontSize: 15, color: SOFT });
text(s, "Vishal Bharathi G · IIIT Sri City", 0.8, 6.18, 11.7, 0.4, { fontSize: 15, bold: true, color: C.background1 });
notes(s, "13:05 – 13:15 · 10 s", `Thank you. In one line: G-ABRAG knows when to stop retrieving, and when to trust its answer. I am happy to take questions, and I can show any part live.`);

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
});
