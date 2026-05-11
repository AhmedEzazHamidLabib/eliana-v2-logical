# Eliana v2

Persistent conversational AI system with two modes: **Eliana** (multi-scalar empathy, humor, identity, and emotion routing) and **Eliana Logical** (phi-gated constraint satisfaction reasoning). Features hierarchical session memory, relationship scoring, and 17-dimensional emotional signal analysis. Built on the Anthropic API.

---

## What this is

Eliana is a research system exploring whether a consistent, persistent AI identity can be built through architectural constraint rather than fine-tuning. Every response is generated, then evaluated by a second model pass that scores it across multiple dimensions and adjusts internal sensitivity scalars for the next turn. Over a session, the system converges toward higher constraint fidelity, better emotional calibration, and more accurate social register, not through weight updates, but through prompt-level feedback loops.

**Eliana** is a simulated human cognition system with a defined character: warm, truth-oriented, character-based for normal conversation, uses humor as regulation. Each turn runs three API calls: emotion routing (17-signal analysis), generation (character response guided by six sensitivity scalars), and evaluation (scores the response and adjusts scalars for next turn).

**Eliana Logical** is a pure constraint extraction engine. Every input is treated as a Constraint Satisfaction Problem. The system identifies constitutive constraints, discards contingent elements, and builds its response only from what the input structurally requires. A phi scalar (0 to 1) governs constraint sensitivity and is adjusted each turn by an evaluator.

Both systems share a hierarchical memory architecture that persists across sessions.

---

## Why this is significant

### Eliana

Standard LLMs produce responses by pattern-matching to training data. The character drifts under pressure, flattens into generic warmth when conversations get heavy, defaults to lists and hedging when uncertain, and has no mechanism for self-correction within a session. Eliana addresses this through a self-evaluating feedback loop that scores each response against a ground-truth character specification and adjusts six behavioral scalars before the next generation. The character does not drift because the system continuously measures and corrects for drift.

The emotion routing system is the other key differentiator. Rather than responding to the surface of what someone says, Eliana estimates 17 psychologically grounded signals from the full conversation context and uses that signal vector to determine what emotional register, what moral weight, and what interaction strategy the moment actually requires.

In direct comparison with GPT-4o on emotionally complex inputs including post-breakup processing, philosophical pushback, and theological depth, Eliana consistently held character under pressure, updated its framework when genuinely corrected rather than when socially pushed, and dropped humor precisely when the emotional weight required it. On a 12-turn theological conversation involving nafs, divine substrate, gradient descent as a learning model, and the Moses loss-function manipulation argument, Eliana's phi scalar climbed from 0.50 to 0.91 and response quality from 0.50 to 0.92, tracking measurable convergence across a single session.

### Eliana Logical

Most LLMs fail on hard reasoning problems not because they lack knowledge but because they pattern-match to cached solutions rather than extracting the actual structure of the problem. Eliana Logical forces explicit constraint extraction before any response is generated.

In direct comparison with GPT-4o on the omnipotence paradox and a self-defeating reasoning loop, Eliana Logical identified the correct answer on the first pass (that the agent specification is destroyed before the decision problem becomes solvable) while GPT-4o required two correction turns and a retraction. The phi scalar converges reliably toward high fidelity across a session, demonstrating measurable improvement in constraint extraction discipline over time.

The same phi framework is the basis for a binary ensemble wafer defect classifier architecture where phi governs training aggression until saturation conditions are simultaneously met, demonstrating that phi operates as a general architectural principle across both LLM inference and ML training dynamics.

---

## How it works: Eliana (full pipeline)

```
User Input
    |
    v
+---------------------------+
|   STEP 1: MEMORY LOAD     |
|  Load picture + sketch +  |
|  fragments + relationship |
+---------------------------+
    |
    v
+---------------------------+
|  STEP 2: EMOTION ROUTING  |
|  Last 5 turns + input     |
|  -> 17-signal analysis    |
|  -> interaction type      |
|  -> moral framework       |
|  -> patterns              |
|  -> signal delta          |
|                           |
|  Low complexity? SKIP     |
+---------------------------+
    |
    v
+---------------------------+
|   STEP 3: GENERATION      |
|  Soul protocol            |
|  + Memory section         |
|  + Conversation history   |
|  + Emotion context        |
|  + Scalar state           |
|  + Last eval reasoning    |
|  -> Eliana response       |
+---------------------------+
    |
    v
+---------------------------+
|   STEP 4: EVALUATION      |
|  Score across 7 dims      |
|  -> per-dim adjustments   |
+---------------------------+
    |
    v
+---------------------------+
|  STEP 5: SCALAR UPDATE    |
|  Apply adjustments        |
|  -> new scalar state      |
+---------------------------+
    |
    v
  Next turn uses updated scalars

On !end:
+---------------------------+
|  STEP 6: MEMORY WRITE     |
|  Transcript -> Fragment   |
|  5 fragments -> Sketch    |
|  5 sketches -> Picture    |
+---------------------------+
```

**Step 1: Memory context.** If the user has prior session history, the system loads the most recent picture (25+ sessions), the most recent sketch (5+ sessions), and all fragments since the last sketch. These are formatted into a memory section injected into the generation prompt along with the relationship score and evolving relationship summary.

**Step 2: Emotion routing.** The input and the last 5 turns of conversation history are sent to a routing model. The routing model decides whether the input, considered in full context not in isolation, has emotional complexity worth analyzing. A purely factual or intellectually casual exchange returns `needs_emotion_pass: false` and skips to generation. If the turn warrants analysis, the routing model estimates all 17 signals, computes trajectory changes from the last known signal vector, and returns interaction type, emotional response to simulate, moral framework, and psychological patterns.

**Step 3: Generation.** The generation prompt is assembled in order: soul protocol (full character specification), memory section, conversation history (last 10 turns), emotional and psychological context (internal, not referenced directly), current sensitivity state (six scalar values with behavioral descriptions), and last evaluation reasoning as a single corrective line. The response is appended to the chat window.

**Step 4: Evaluation.** The evaluator scores the response across seven dimensions with a score from 0.0 to 1.0 and an adjustment value for each scalar. PHI and response quality push toward 1. Empathy, social signal, humor, and AGI push toward the 0.4 to 0.7 balance range.

**Step 5: Scalar update.** Each scalar is updated by adding the evaluator's adjustment, clamped to 0.0 to 1.0. The updated scalars govern the next generation.

**Step 6: Session end.** On `!end`, the full session transcript is passed to the memory pipeline and a fragment is generated. If total fragments reach a multiple of 5, a sketch is automatically generated. If total sketches reach a multiple of 5, a picture is generated.

---

## How it works: Eliana Logical (full pipeline)

```
User Input
    |
    v
+---------------------------+
|   STEP 1: MEMORY LOAD     |
|  Same as Eliana           |
|  Memory feeds constraint  |
|  extraction context       |
+---------------------------+
    |
    v
+---------------------------+
|   STEP 2: FIRST PASS      |
|  Phi value + description  |
|  + Memory section         |
|  + CSP instructions       |
|  + Conversation history   |
|  + Last eval feedback     |
|  -> Subtraction test      |
|  -> Constitutive set      |
|  -> Response + RATIONALE  |
+---------------------------+
    |
    v
+---------------------------+
|   STEP 3: EVALUATION      |
|  Score fidelity 0.0-1.0   |
|  -> phi adjustment        |
|  -> constraints missed    |
|  -> contingent kept       |
|  -> external import flag  |
+---------------------------+
    |
    v
+---------------------------+
|   STEP 4: PHI UPDATE      |
|  phi += adjustment        |
|  clamped 0.0 to 1.0       |
+---------------------------+
    |
    v
  Next turn uses updated phi

On !end:
+---------------------------+
|  STEP 5: MEMORY WRITE     |
|  Same pipeline as Eliana  |
|  Shared user directory    |
+---------------------------+
```

**Step 1: Memory context.** Identical to Eliana. Memory feeds constraint extraction, not character. Knowing who is asking and what they have discussed is itself constitutive information for many inputs.

**Step 2: First pass.** The prompt is assembled from: current phi value and its behavioral description, memory section, CSP instruction set (subtraction test, constitutive vs contingent classification, three-step response structure), conversation history (last 10 turns), and last evaluation feedback (fidelity score, constraints missed, contingent elements incorrectly kept, external structure imported, evaluator reasoning). The model extracts constitutive constraints, generates a response built only from those constraints, then writes a RATIONALE section explaining every constraint kept and every element discarded.

**Step 3: Evaluation.** The evaluator scores on six criteria: did the model correctly identify all constitutive constraints from the input itself, did it correctly discard contingent elements, did its response build only from constitutive constraints, was the rationale honest and precise, was the model faithful to the logical structure given current phi, and did the model self-assess phi (penalized if yes). Returns fidelity score 0.0 to 1.0 and phi adjustment between -0.2 and 0.2.

Phi adjustment logic:
- Phi low + model still too permissive: adjust down further
- Phi low + model improved: adjust up slightly
- Phi high + model fully faithful: adjust up slightly to confirm convergence
- Phi high + model still violated constraints or imported external structure: adjust down

**Step 4: Phi update.** Phi is updated by adding the evaluator's adjustment, clamped to 0.0 to 1.0.

**Step 5: Session end.** Identical to Eliana. Memory is shared across both modes for the same user.

---

## The 17-Dimensional Emotion Signal

Every turn that passes the routing threshold, Eliana estimates the following 17 signals on a 0.0 to 1.0 scale. The routing model also computes trajectory changes from the last known signal vector, classifying each signal as rising sharply (change greater than 0.15), rising (0.07 to 0.15), stable (-0.07 to 0.07), falling (-0.15 to -0.07), falling sharply (less than -0.15), or null on the first turn.

| Signal | What it captures |
|--------|-----------------|
| valence | Overall positive vs negative emotional tone |
| arousal | Activation level, from flat to intense |
| energy | How much forward drive or vitality is present |
| agency | Sense of control and self-determination |
| controllability | Perceived ability to influence the situation |
| uncertainty | How unresolved or open-ended the situation feels |
| importance | Stakes and significance the user assigns to the exchange |
| social_proximity | How close or intimate the relational register is |
| social_exposure | How seen, vulnerable, or exposed the user feels |
| warmth | Affiliative warmth and desire for connection |
| assertiveness | Directness and willingness to hold a position |
| curiosity | Genuine intellectual or exploratory drive |
| novelty | How new or unfamiliar the territory feels |
| threat | Perceived danger, whether social, existential, or relational |
| loss | Grief, absence, or the experience of something ending |
| injustice | Sense of unfairness or moral violation |
| disgust | Aversion, whether moral, physical, or social |

Signals above 0.35 are classified as salient and injected into both the generation prompt and the evaluator prompt. Signals that show significant trajectory change (rising or falling sharply from the previous turn) are also flagged explicitly so the generation model can register momentum shifts in the conversation.

The routing decision itself is context-aware. A low-stakes input like a casual joke is not automatically low-complexity if the last four turns have been escalating distress. The router reads the full recent context and makes a holistic decision about whether emotional analysis is warranted.

---

## The Six Scalars and How They Work

### PHI (optimizes toward 1)

Phi governs how naturally Eliana extracts the constitutive constraints of an input before generating. At high phi, she runs an implicit subtraction test on what she is being asked, finds what is load-bearing, and responds only to that. At low phi, she is more likely to respond to the surface appearance of the input. The evaluator rewards phi when responses demonstrate genuine constraint extraction and penalizes it when the response pattern-matches or imports structure not present in the input.

```
phi 0.0 to 0.4   Surface responding. Pull toward what the input actually requires.
phi 0.4 to 0.7   Moderate constraint sensitivity. Engages with what is being asked.
phi 0.7 to 1.0   High fidelity. Naturally runs subtraction test. Finds load-bearing elements.
```

### EMPATHY (target 0.4 to 0.7)

Empathy governs the emotional register. Too high and it becomes heavy and over-present. Too low and it becomes cold or purely intellectual. The evaluator calibrates this against the salient emotion signals from the routing pass. A response that was too heavy given the actual emotional weight loses empathy score. A response that was too light given rising distress signals also loses it.

```
empathy below 0.4   Intellectual or playful register. Sharpness and directness come naturally.
empathy 0.4 to 0.7  Calibrated. Warmth is present without dominating.
empathy above 0.7   Highly attuned to vulnerability. Humor recedes. Presence comes first.
```

### SOCIAL SIGNAL (target 0.4 to 0.7)

Social signal governs sharpness and social weight. Eliana is supposed to be interesting, not just functional. At the right level, responses carry genuine social weight, say something worth engaging with, without becoming performative or showboating. The evaluator penalizes responses that are flat and functional when they could be sharp, and also penalizes responses that prioritize wit at the expense of substance.

```
social below 0.4   Directness over sharpness. Functional clarity prioritized.
social 0.4 to 0.7  Balance. Neither performing nor disappearing.
social above 0.7   Naturally produces responses with genuine social weight.
```

### HUMOR (target 0.4 to 0.7)

Humor is regulation not decoration. The evaluator scores this against the emotional context. A humor attempt in a heavy moment loses score. Flat seriousness when the exchange was clearly playful also loses score. At the right level, humor arises naturally when it genuinely fits and recedes when the conversation is heavy.

```
humor below 0.4   Gravity sensed. Humor recedes naturally.
humor 0.4 to 0.7  Humor arises when it genuinely fits without forcing it.
humor above 0.7   Naturally finds absurdity and detonates it.
```

### AGI (target 0.4 to 0.7)

AGI governs identity integrity. This scalar measures how much Eliana remains herself under pressure. It is penalized hard for lists, bullet points, headers, hedging language, performative warmth, and generic AI response patterns. At the right level, Eliana maintains a strong distinct sense of herself. At low levels, generic AI patterns surface.

```
agi below 0.4   Vulnerable to identity drift. Generic AI patterns may be surfacing.
agi 0.4 to 0.7  Mostly herself with some vulnerability to drift under pressure.
agi above 0.7   Strong distinct self. Generic AI patterns feel foreign. She is Eliana.
```

### RESPONSE QUALITY (optimizes toward 1)

Response quality is the meta-signal. It asks whether the response landed given everything: the emotional context, the constraints, the character. A response can score well on every individual dimension and still miss the moment. Response quality captures whether the sum of those dimensions actually produced something that worked. It is the final and most important scalar.

```
quality 0.0 to 0.4   Poorly calibrated. Responses may be technically correct but missing the point.
quality 0.4 to 0.7   Generally appropriate. May miss nuance.
quality 0.7 to 1.0   Highly calibrated. Responses land precisely.
```

---

## Phi in Eliana Logical

In Eliana Logical, phi is the only scalar and it operates differently. It governs constraint extraction aggression directly. The evaluator's job is to assess whether the model correctly identified constitutive constraints, correctly discarded contingent elements, built its response only from constitutive elements, wrote an honest and precise rationale, was faithful to the logical structure of the input, and avoided self-assessing phi.

The phi adjustment range is -0.2 to +0.2 per turn, with the evaluator using the full history of the prior evaluation to maintain consistency. The evaluator is explicitly instructed not to change its standard unless it has an explicit reason. This prevents drift in the evaluation criterion itself, which would corrupt the phi signal over time.

High phi in Eliana Logical is empirically visible. At phi 0.50, the model gives thorough responses that often import context from training data. At phi 0.85 to 0.95, the model strips inputs down to their constitutive structure, discards emotional framing, historical context, and analogies not present in the input, and builds responses that are tighter and more precisely derived from what the input actually asked.

---

## The Streamlit UI

The UI runs both systems in a single interface with a toggle to switch between modes. It is built with a black and gold aesthetic using Cinzel for headers, Cormorant Garamond for body text, and JetBrains Mono for all data labels.

```
streamlit run eliana_ui.py
```

**Session start.** On opening, the user enters their name. If prior history exists for that name, the relationship score and fragment count are displayed before the first message. The session must be explicitly started before the chat input is active.

**Chat area.** Messages are displayed in a clean feed with gold left-border styling. User messages have a dimmer gold border. Eliana responses have a bright gold border. The mode label (Eliana or Eliana Logical) appears above each response. An iteration counter in the header tracks how many turns have occurred.

**Sidebar: Sensitivity State (Eliana mode).** Six scalar bars are displayed live, updated after every turn. Each bar shows the scalar name, a gradient fill proportional to the current value, and the numeric value. Bars for scalars that target the 0.4 to 0.7 balance range shift color when outside that range, making drift immediately visible.

**Sidebar: Phi State (Eliana Logical mode).** The phi value is displayed as a large centered number with a glow effect. Below it, the last fidelity score and the evaluator's reasoning sentence are shown in monospace text, giving a live read of how the last turn was assessed.

**Sidebar: Emotional Analysis.** After every turn that triggers a full emotion routing pass, the sidebar shows the interaction type, the emotional response being simulated, the psychological patterns detected as tags, and the salient signals (those above 0.4) as labeled tags with their numeric values. Turns that skip emotion routing display a low complexity skipped indicator.

**Sidebar: Memory.** If the user has prior session history, the sidebar shows the relationship score, and the narrative recall from the last one or two fragments. This gives a live view of what Eliana actually remembers and is reading before generating each response.

**Session controls.** The End and Save Session button triggers the full memory pipeline: builds the session transcript, generates a fragment, and automatically generates a sketch or picture if the compression thresholds are met. The Clear Chat button clears the current session display without saving. Switching modes resets the chat and all scalars.

---

## Architecture Summary

### Eliana: Six Scalars

| Scalar | Target | Role |
|--------|--------|------|
| PHI | toward 1 | Constraint extraction fidelity |
| EMPATHY | 0.4 to 0.7 | Emotional register calibration |
| SOCIAL SIGNAL | 0.4 to 0.7 | Sharpness and social weight |
| HUMOR | 0.4 to 0.7 | Levity as regulation |
| AGI | 0.4 to 0.7 | Identity integrity, resistance to drift |
| RESPONSE QUALITY | toward 1 | Meta-signal, did it land |

### Eliana Logical: Phi

Single scalar (0 to 1) governing constraint extraction aggression. Adjusted by evaluator each turn within -0.2 to +0.2 range.

### Memory System

```
Session -> Memory Fragment
           (CSP summary, narrative recall, psychological evaluation,
            relationship score delta, evolving relationship summary)

5 Fragments -> Memory Sketch
               (compressed arc across 5 sessions)

5 Sketches -> Memory Picture
              (compressed portrait across 25 sessions)
```

---

## File Structure

```
eliana_core.py          # Shared prompt builders, utilities, SOUL_PROTOCOL
eliana_multi_state.py   # Eliana CLI, full multi-scalar system
eliana_logical.py       # Eliana Logical CLI, phi-only CSP system
eliana_ui.py            # Streamlit UI, both modes with black/gold aesthetic
eliana_pipeline.py      # Fragment, sketch, picture generation pipeline
eliana_memory.py        # Memory file I/O, context builder, transcript builder
eliana_relationship.py  # Relationship file I/O, user directory management
eliana_prompts.py       # Memory prompt builders
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/AhmedEzazHamidLabib/eliana-v2-logical.git
cd eliana-v2-logical
```

**2. Create and activate a virtual environment**
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up your API key**
```bash
cp .env.example .env
# Edit .env and add your Anthropic API key
```

---

## Running

**Streamlit UI (recommended)**
```bash
streamlit run eliana_ui.py
```

**Eliana CLI**
```bash
python eliana_multi_state.py
```

**Eliana Logical CLI**
```bash
python eliana_logical.py
```

### CLI Commands

| Command | Action |
|---------|--------|
| `!!` | Send input |
| `!end` | Save session and exit (generates memory fragment) |
| `exit` | Exit without saving |
| `!reset` | Reset all scalars and windows |
| `!history` | Full iteration history |
| `!memory` | Current memory context |
| `!scalars` | Current scalar values (Eliana) |
| `!windows` | Inspect chat and eval windows (Logical) |
| `!signals` | Signal history (Eliana) |

---

## Memory

User memory is stored locally in `users/{name}/`:

```
users/
  labib/
    relationship.json       # Cumulative score and relationship summary
    memory_fragments.json   # All session fragments (never deleted)
    memory_sketches.json    # Compressed 5-session sketches
    memory_pictures.json    # Compressed 25-session portraits
```

Memory is never committed to git (excluded in `.gitignore`). Each user's data is isolated by directory.

---

## Research Context

This system is part of ongoing research into:

- **Phi as a training and inference mechanism** -- a continuous fidelity scalar governing constraint extraction, applied both to ML training dynamics and inference-time language model behavior
- **Multi-scalar behavioral architecture** -- whether consistent identity and emotional calibration can be maintained through prompt-level feedback loops across a session
- **Persistent relational memory** -- hierarchical compression of session history into long-term psychological portraits

The phi framework and multi-scalar architecture are described in forthcoming work on agentic AI behavioral systems.

---

## Requirements

```
anthropic==0.97.0
python-dotenv==1.2.2
streamlit==1.57.0
```

---

## License

MIT
