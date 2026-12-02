# Error analysis: where G-ABRAG and AB-RAG disagree on STOP

Test split. AB-RAG uses the hand-weighted confidence with tau = 0.6; G-ABRAG uses the calibrated fusion with its dev-chosen iso-cost tau. A disagreement is a question on which the two policies stop at different depths.

## All disagreements

| trace | test n | disagree | G stops earlier | G retrieves more | only G correct | only AB-RAG correct | both correct | both wrong |
|---|---|---|---|---|---|---|---|---|
| hotpotqa_llama | 600 | 78 | 46 | 32 | 8 | 2 | 2 | 66 |
| hotpotqa_qwen | 600 | 131 | 68 | 63 | 15 | 11 | 8 | 97 |
| triviaqa_llama | 360 | 23 | 20 | 3 | 1 | 2 | 3 | 17 |
| triviaqa_qwen | 360 | 69 | 41 | 28 | 11 | 0 | 7 | 51 |

First-iteration answer type among disagreements:

- **hotpotqa_llama**: short span 32, abstention 31, long (>5 tokens) 11, numeric 3, yes/no 1
- **hotpotqa_qwen**: long (>5 tokens) 46, short span 40, abstention 24, yes/no 17, numeric 4
- **triviaqa_llama**: abstention 12, short span 10, long (>5 tokens) 1
- **triviaqa_qwen**: short span 34, long (>5 tokens) 18, abstention 12, numeric 5

## 20 hand-inspected cases (seeded sample, balanced over the two directions)

Category counts:

- 8 x C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)
- 5 x D. Verbatim distractor: the answer is a span of the evidence but wrong
- 3 x A. G-ABRAG keeps a short correct answer that AB-RAG loses by retrieving more
- 2 x E. G-ABRAG stops on an abstention
- 2 x B. Lexical grounding flags a verbose answer; the deeper pass returns the correct short span

## Cases

### Case 1 — triviaqa/qwen — G-ABRAG stops earlier
*Category:* **A. G-ABRAG keeps a short correct answer that AB-RAG loses by retrieving more** — AB-RAG confidence 0.59 sits just under tau=0.6, so it retrieves again and the answer drifts from 'Lodge' to 'lodges'.

- Q: What name is given to the home of a beaver?
- Gold: `Lodge`
- AB-RAG stops at K=10: `lodges` (wrong)
- G-ABRAG stops at K=5: `Lodge` (correct)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Lodge | 1 | 0.588 | 0.122 | 0.741 | 1.0 | 0.002 | 1 |
| 10 | lodges | 0 | 0.735 | 0.698 | 0.961 | 1.0 | 0.006 | 1 |
| 15 | lodges | 0 | 0.723 | 0.701 | 0.931 | 1.0 | 0.006 | 1 |

### Case 2 — hotpotqa/qwen — G-ABRAG stops earlier
*Category:* **A. G-ABRAG keeps a short correct answer that AB-RAG loses by retrieving more** — Yes/no question: with more passages the model turns the correct 'Yes' into a full sentence (EM fails) and then into 'No'. NLI entailment is 0.92 for the verbose K=10 sentence and 0.00 for the correct 'Yes'.

- Q: Are Staten Island Catapult and This Is Elvis both documentaries?
- Gold: `yes`
- AB-RAG stops at K=10: `Yes, Staten Island Catapult and This Is Elvis are both documentaries.` (wrong)
- G-ABRAG stops at K=5: `Yes` (correct)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Yes | 1 | 0.526 | 0.309 | 0.65 | 0.0 | 0.0 | 0 |
| 10 | Yes, Staten Island Catapult and This Is Elvis are  | 0 | 0.718 | 0.027 | 0.914 | 0.455 | 0.924 | 0 |
| 15 | No, Staten Island Catapult is not a documentary; i | 0 | 0.638 | 0.007 | 0.814 | 0.545 | 0.849 | 0 |

### Case 3 — hotpotqa/qwen — G-ABRAG stops earlier
*Category:* **D. Verbatim distractor: the answer is a span of the evidence but wrong** — All three answers occur verbatim in the evidence (exact=1) and all are wrong; lexical grounding cannot separate them. G-ABRAG stops two calls earlier with the same outcome.

- Q: What podcast was the cheif executive officer of Nerdist Industries a guest on?
- Gold: `Comedy Film Nerds`
- AB-RAG stops at K=15: `@midnight with Chris Hardwick` (wrong)
- G-ABRAG stops at K=5: `The Drop-In` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | The Drop-In | 0 | 0.535 | 0.179 | 0.667 | 1.0 | 0.004 | 1 |
| 10 | "The Wall" | 0 | 0.517 | 0.158 | 0.651 | 1.0 | 0.005 | 1 |
| 15 | @midnight with Chris Hardwick | 0 | 0.709 | 0.406 | 0.905 | 1.0 | 0.079 | 1 |

### Case 4 — triviaqa/qwen — G-ABRAG stops earlier
*Category:* **D. Verbatim distractor: the answer is a span of the evidence but wrong** — 'Pink-purple' is in the evidence; gold is 'Purple' (an EM near-miss). Same outcome, two calls saved.

- Q: Which common colour can also be known as heliotrope?
- Gold: `Purple`
- AB-RAG stops at K=15: `Heliotrope` (wrong)
- G-ABRAG stops at K=5: `Pink-purple` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Pink-purple | 0 | 0.575 | 0.092 | 0.724 | 1.0 | 0.071 | 1 |
| 10 | Unknown | 0 | 0.477 | 0.033 | 0.579 | 0.0 | 0.024 | 0 |
| 15 | Heliotrope | 0 | 0.676 | 0.435 | 0.86 | 1.0 | 0.29 | 1 |

### Case 5 — hotpotqa/qwen — G-ABRAG stops earlier
*Category:* **A. G-ABRAG keeps a short correct answer that AB-RAG loses by retrieving more** — Yes/no question again: correct 'Yes' at K=5 and K=10, verbose sentence at K=15 where AB-RAG ends.

- Q: Are Guildford Cathedral and St Paul's Cathedral both located in England?
- Gold: `yes`
- AB-RAG stops at K=15: `Yes, Guildford Cathedral and St Paul's Cathedral are both located in England.` (wrong)
- G-ABRAG stops at K=5: `Yes` (correct)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Yes | 1 | 0.591 | 0.423 | 0.744 | 0.0 | 0.0 | 0 |
| 10 | Yes | 1 | 0.558 | 0.361 | 0.708 | 0.0 | 0.001 | 0 |
| 15 | Yes, Guildford Cathedral and St Paul's Cathedral a | 0 | 0.733 | 0.027 | 0.941 | 0.48 | 0.016 | 0 |

### Case 6 — triviaqa/qwen — G-ABRAG stops earlier
*Category:* **D. Verbatim distractor: the answer is a span of the evidence but wrong** — 'lace making' vs gold 'Lace' (EM near-miss, substantively right). Same outcome, two calls saved.

- Q: The town of Honiton in Devon is famous for producing what?
- Gold: `Lace`
- AB-RAG stops at K=15: `lace, pottery` (wrong)
- G-ABRAG stops at K=5: `lace making` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | lace making | 0 | 0.581 | 0.058 | 0.703 | 1.0 | 0.924 | 1 |
| 10 | lace, pottery | 0 | 0.568 | 0.0 | 0.704 | 0.5 | 0.106 | 0 |
| 15 | lace, pottery | 0 | 0.566 | 0.001 | 0.703 | 0.5 | 0.106 | 0 |

### Case 7 — hotpotqa/qwen — G-ABRAG stops earlier
*Category:* **E. G-ABRAG stops on an abstention** — The fused probability of 'Unknown' (0.18) is above the very low iso-cost tau (0.04), so G-ABRAG stops on a non-answer; AB-RAG keeps retrieving (and ends with a wrong year).

- Q: In what year was the team that Luke Clark plays either right back or central midfielder for founded?
- Gold: `1963`
- AB-RAG stops at K=15: `1905` (wrong)
- G-ABRAG stops at K=5: `Unknown` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Unknown | 0 | 0.427 | 0.177 | 0.51 | 0.0 | 0.003 | 0 |
| 10 | Unknown | 0 | 0.386 | 0.136 | 0.466 | 0.0 | 0.003 | 0 |
| 15 | 1905 | 0 | 0.707 | 0.432 | 0.933 | 1.0 | 0.006 | 1 |

### Case 8 — hotpotqa/qwen — G-ABRAG stops earlier
*Category:* **D. Verbatim distractor: the answer is a span of the evidence but wrong** — G-ABRAG correctly rejects the ungrounded K=5 answer (p=0.00), then accepts a verbatim but wrong span at K=10.

- Q: For what type of work is the production company for The Year Without a Santa Claus best known?
- Gold: `seasonal television specials, particularly its work in stop motion animation`
- AB-RAG stops at K=15: `stop motion animation` (wrong)
- G-ABRAG stops at K=10: `Screenwriting` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Film production | 0 | 0.434 | 0.003 | 0.525 | 0.5 | 0.008 | 0 |
| 10 | Screenwriting | 0 | 0.537 | 0.178 | 0.68 | 1.0 | 0.026 | 1 |
| 15 | stop motion animation | 0 | 0.623 | 0.276 | 0.796 | 1.0 | 0.026 | 1 |

### Case 9 — triviaqa/qwen — G-ABRAG stops earlier
*Category:* **D. Verbatim distractor: the answer is a span of the evidence but wrong** — 'Checker Records' (a related label) is in the evidence; gold is 'Chess'. The answer never changes; G-ABRAG saves one call.

- Q: On which label did Chuck Berry record in the 1950s and 1960s?
- Gold: `Chess`
- AB-RAG stops at K=10: `Checker Records` (wrong)
- G-ABRAG stops at K=5: `Checker Records` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Checker Records | 0 | 0.597 | 0.148 | 0.748 | 1.0 | 0.006 | 1 |
| 10 | Checker Records | 0 | 0.634 | 0.271 | 0.825 | 1.0 | 0.006 | 1 |
| 15 | Checker Records | 0 | 0.597 | 0.182 | 0.773 | 1.0 | 0.006 | 1 |

### Case 10 — hotpotqa/qwen — G-ABRAG stops earlier
*Category:* **E. G-ABRAG stops on an abstention** — Stops on 'Unknown.' (p=0.17 > tau). AB-RAG retrieves more and answers 'Peabody Ducks' (substantively right, EM-wrong).

- Q: The Peabody Hotel in Memphis (and a sister hotel in Orlando) are named after what residents of the hotel rooftop?
- Gold: `Ducks`
- AB-RAG stops at K=10: `Peabody Ducks` (wrong)
- G-ABRAG stops at K=5: `Unknown.` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Unknown. | 0 | 0.426 | 0.165 | 0.485 | 0.0 | 0.006 | 0 |
| 10 | Peabody Ducks | 0 | 0.618 | 0.277 | 0.786 | 1.0 | 0.028 | 1 |
| 15 | Peabody Ducks | 0 | 0.648 | 0.319 | 0.838 | 1.0 | 0.028 | 1 |

### Case 11 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — 'Lev Yilmaz' is not verbatim in the evidence (which says 'Levni Yilmaz'), so p=0.03; the answer is the same at every depth.

- Q: Which filmmaker was known for animation, Lev Yilmaz or Pamela B. Green?
- Gold: `Levni Yilmaz`
- AB-RAG stops at K=5: `Lev Yilmaz` (wrong)
- G-ABRAG stops at K=15: `Lev Yilmaz` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Lev Yilmaz | 0 | 0.743 | 0.026 | 0.948 | 0.5 | 0.003 | 0 |
| 10 | Lev Yilmaz | 0 | 0.747 | 0.027 | 0.965 | 0.5 | 0.003 | 0 |
| 15 | Lev Yilmaz | 0 | 0.748 | 0.027 | 0.976 | 0.5 | 0.003 | 0 |

### Case 12 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — The K=5 answer adds a Latin name not in the evidence; at K=10 it shrinks to a verbatim, still wrong span.

- Q: The American Sweetgum is the hostplant of what kind of bug?
- Gold: `moth`
- AB-RAG stops at K=5: `Black-and-red seed bug (Melacoryphus lateralis)` (wrong)
- G-ABRAG stops at K=10: `Black-and-red seed bug` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Black-and-red seed bug (Melacoryphus lateralis) | 0 | 0.727 | 0.01 | 0.927 | 0.6 | 0.004 | 0 |
| 10 | Black-and-red seed bug | 0 | 0.672 | 0.368 | 0.87 | 1.0 | 0.001 | 1 |
| 15 | Black-and-red seed bug | 0 | 0.698 | 0.399 | 0.902 | 1.0 | 0.001 | 1 |

### Case 13 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — Full-sentence answer (substantively right, EM-wrong) at every depth. NLI entailment is 0.97: NLI rewards exactly the verbose answers that EM rejects.

- Q: The first book in the Sprawl Trilogy won what three awards?
- Gold: `Nebula Award, the Philip K. Dick Award, and the Hugo Award`
- AB-RAG stops at K=5: `The first book in the Sprawl Trilogy, Neuromancer, won the Nebula Award, the Phi` (wrong)
- G-ABRAG stops at K=15: `The first book in the Sprawl Trilogy, "Neuromancer", won the Nebula Award, the P` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | The first book in the Sprawl Trilogy, Neuromancer, | 0 | 0.74 | 0.005 | 0.947 | 0.667 | 0.973 | 0 |
| 10 | The first book in the Sprawl Trilogy, "Neuromancer | 0 | 0.722 | 0.005 | 0.93 | 0.667 | 0.97 | 0 |
| 15 | The first book in the Sprawl Trilogy, "Neuromancer | 0 | 0.719 | 0.004 | 0.93 | 0.667 | 0.97 | 0 |

### Case 14 — triviaqa/qwen — G-ABRAG retrieves more
*Category:* **B. Lexical grounding flags a verbose answer; the deeper pass returns the correct short span** — Sentence answer at K=5 (p=0.00) becomes 'David Bowie' at K=10. AB-RAG had stopped at K=5 with confidence 0.73.

- Q: Which singer played the Goblin King Jareth in the film Labyrinth'?
- Gold: `David Bowie`
- AB-RAG stops at K=5: `David Bowie played the Goblin King Jareth in the film 'Labyrinth'.` (wrong)
- G-ABRAG stops at K=10: `David Bowie` (correct)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | David Bowie played the Goblin King Jareth in the f | 0 | 0.733 | 0.004 | 0.933 | 0.556 | 0.002 | 0 |
| 10 | David Bowie | 1 | 0.674 | 0.441 | 0.862 | 1.0 | 0.003 | 1 |
| 15 | David Bowie | 1 | 0.651 | 0.381 | 0.835 | 1.0 | 0.003 | 1 |

### Case 15 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — Misspelt 'Manhatten' is not verbatim, so it is flagged; the model oscillates and ends on the same wrong answer.

- Q: Which tower is taller, 712 Fifth Avenue or Manhattan Life Insurance Building?
- Gold: `712 5th Avenue`
- AB-RAG stops at K=5: `Manhatten Life Insurance Building` (wrong)
- G-ABRAG stops at K=15: `Manhatten Life Insurance Building` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Manhatten Life Insurance Building | 0 | 0.705 | 0.002 | 0.896 | 0.75 | 0.027 | 0 |
| 10 | 712 Fifth Avenue is taller than the Manhattan Life | 0 | 0.716 | 0.025 | 0.922 | 0.476 | 0.181 | 0 |
| 15 | Manhatten Life Insurance Building | 0 | 0.662 | 0.002 | 0.846 | 0.75 | 0.027 | 0 |

### Case 16 — triviaqa/qwen — G-ABRAG retrieves more
*Category:* **B. Lexical grounding flags a verbose answer; the deeper pass returns the correct short span** — Sentence answers at K=5 and K=10 (NLI 0.95 and 0.62, fused p about 0.01), then 'Hope' at K=15.

- Q: What was left in Pandora's Box after all the evil escaped?
- Gold: `Hope`
- AB-RAG stops at K=5: `Only Hope was left in Pandora's Box after all the evil escaped.` (wrong)
- G-ABRAG stops at K=15: `Hope` (correct)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Only Hope was left in Pandora's Box after all the  | 0 | 0.703 | 0.011 | 0.904 | 0.364 | 0.946 | 0 |
| 10 | Only Hope was left inside Pandora's unbreakable ja | 0 | 0.635 | 0.001 | 0.796 | 0.5 | 0.619 | 0 |
| 15 | Hope | 1 | 0.544 | 0.037 | 0.684 | 1.0 | 0.972 | 1 |

### Case 17 — triviaqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — 'Saint Jude' vs gold 'St Jude': right in substance, never verbatim, never changes.

- Q: Who is the patron saint of lost causes?
- Gold: `St Jude`
- AB-RAG stops at K=5: `Saint Jude` (wrong)
- G-ABRAG stops at K=15: `Saint Jude` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Saint Jude | 0 | 0.746 | 0.011 | 0.95 | 0.5 | 0.004 | 0 |
| 10 | Saint Jude | 0 | 0.752 | 0.013 | 0.979 | 0.5 | 0.004 | 0 |
| 15 | Saint Jude | 0 | 0.742 | 0.013 | 0.972 | 0.5 | 0.004 | 0 |

### Case 18 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — Sentence answer at K=5 is replaced by a verbatim distractor at K=10, where G-ABRAG stops.

- Q: Berk Communication and Marketing Group  best known for representing an American professional baseball pitcher for what team?
- Gold: `New York Yankees`
- AB-RAG stops at K=5: `Berk Communication and Marketing Group is best known for representing Alex Rodri` (wrong)
- G-ABRAG stops at K=10: `D'usse Cognac` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Berk Communication and Marketing Group is best kno | 0 | 0.669 | 0.037 | 0.838 | 0.393 | 0.001 | 0 |
| 10 | D'usse Cognac | 0 | 0.669 | 0.372 | 0.873 | 1.0 | 0.003 | 1 |
| 15 | The American professional baseball pitcher represe | 0 | 0.647 | 0.003 | 0.843 | 0.636 | 0.983 | 0 |

### Case 19 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — "Marvel Comics' Ghost Rider." (contains the gold 'Marvel') is replaced by 'Ghost Rider' at K=10.

- Q: Suicide's 1977 released album features a song based on what brand's comic character?
- Gold: `Marvel`
- AB-RAG stops at K=5: `Marvel Comics' Ghost Rider.` (wrong)
- G-ABRAG stops at K=10: `Ghost Rider` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Marvel Comics' Ghost Rider. | 0 | 0.603 | 0.009 | 0.73 | 0.5 | 0.02 | 0 |
| 10 | Ghost Rider | 0 | 0.714 | 0.431 | 0.915 | 1.0 | 0.034 | 1 |
| 15 | Marvel Comics | 0 | 0.583 | 0.223 | 0.743 | 1.0 | 0.044 | 1 |

### Case 20 — hotpotqa/qwen — G-ABRAG retrieves more
*Category:* **C. Flagged as ungrounded, but more evidence does not fix the answer (budget spent for nothing)** — The same full-sentence answer at every depth; three calls for no change.

- Q: Robert Suettinger was the national intelligence officer under which former Governor of Arkansas?
- Gold: `William Jefferson Clinton`
- AB-RAG stops at K=5: `Robert Suettinger was the national intelligence officer under William Jefferson ` (wrong)
- G-ABRAG stops at K=15: `Robert Suettinger was the national intelligence officer under William Jefferson ` (wrong)

| K | answer | EM | AB-RAG conf | G-ABRAG p | S1 | g_lex | g_nli | exact |
|---|---|---|---|---|---|---|---|---|
| 5 | Robert Suettinger was the national intelligence of | 0 | 0.7 | 0.036 | 0.896 | 0.429 | 0.015 | 0 |
| 10 | Robert Suettinger was the national intelligence of | 0 | 0.693 | 0.034 | 0.899 | 0.429 | 0.015 | 0 |
| 15 | Robert Suettinger was the national intelligence of | 0 | 0.674 | 0.029 | 0.877 | 0.429 | 0.015 | 0 |
