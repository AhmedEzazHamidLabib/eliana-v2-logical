import streamlit as st
import json
import os
from collections import deque
from anthropic import Anthropic
from dotenv import load_dotenv

from eliana_core import (
    client,
    extract_json,
    clamp,
    update_scalars,
    update_phi,
    run_emotion_routing,
    build_generation_prompt,
    build_evaluator_prompt,
    build_first_pass_prompt,
    build_evaluator_prompt_logical,
)

try:
    from eliana_memory_generator import generate_fragment
    from eliana_memory import build_memory_context, build_session_transcript
    from eliana_memory_prompts import build_memory_section_prompt
    MEMORY_AVAILABLE = True
except ImportError:
    MEMORY_AVAILABLE = False

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Eliana",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — black / gold
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=JetBrains+Mono:wght@300;400;500&family=Cinzel:wght@400;600&display=swap');

:root {
    --gold:        #C9A84C;
    --gold-light:  #E2C97E;
    --gold-dim:    #7A6230;
    --black:       #0A0A0A;
    --black-2:     #111111;
    --black-3:     #1A1A1A;
    --black-4:     #222222;
    --white-soft:  #E8E0D0;
    --white-dim:   #8A8070;
    --red-signal:  #C0392B;
    --teal-signal: #1ABC9C;
}

html, body, [class*="css"] {
    background-color: var(--black) !important;
    color: var(--white-soft) !important;
    font-family: 'Cormorant Garamond', Georgia, serif;
}

[data-testid="stSidebar"] {
    background: var(--black-2) !important;
    border-right: 1px solid var(--gold-dim) !important;
}
[data-testid="stSidebar"] * { color: var(--white-soft) !important; }

.main .block-container {
    background: var(--black) !important;
    padding-top: 1rem !important;
    max-width: 100% !important;
}

.eliana-wordmark {
    font-family: 'Cinzel', serif;
    font-size: 2.4rem;
    font-weight: 600;
    color: var(--gold);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    text-shadow: 0 0 40px rgba(201,168,76,0.3);
    margin: 0;
    line-height: 1;
}
.eliana-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--gold-dim);
    letter-spacing: 0.25em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}
.mode-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    padding: 0.2rem 0.7rem;
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    border-radius: 2px;
    margin-top: 0.5rem;
}

.gold-divider {
    border: none;
    border-top: 1px solid var(--gold-dim);
    margin: 1rem 0;
    opacity: 0.5;
}

.msg-user {
    background: var(--black-3);
    border-left: 2px solid var(--gold-dim);
    padding: 0.9rem 1.1rem;
    margin: 0.5rem 0;
    border-radius: 0 4px 4px 0;
    font-size: 1rem;
    color: var(--white-soft);
}
.msg-eliana {
    background: var(--black-4);
    border-left: 2px solid var(--gold);
    padding: 0.9rem 1.1rem;
    margin: 0.5rem 0;
    border-radius: 0 4px 4px 0;
    font-size: 1rem;
    color: var(--white-soft);
    line-height: 1.65;
}
.msg-label-user {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--gold-dim);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.msg-label-eliana {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--gold);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}

.scalar-row { margin: 0.4rem 0; }
.scalar-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--gold-dim);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.15rem;
}
.scalar-bar-bg {
    background: var(--black-4);
    border-radius: 1px;
    height: 4px;
    width: 100%;
    position: relative;
}
.scalar-bar-fill {
    height: 4px;
    border-radius: 1px;
    background: linear-gradient(90deg, var(--gold-dim), var(--gold));
    transition: width 0.6s ease;
}
.scalar-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--gold);
    float: right;
    margin-top: -0.9rem;
}

.phi-display {
    text-align: center;
    padding: 1.2rem;
    border: 1px solid var(--gold-dim);
    border-radius: 4px;
    background: var(--black-2);
    margin-bottom: 1rem;
}
.phi-number {
    font-family: 'Cinzel', serif;
    font-size: 3rem;
    color: var(--gold);
    line-height: 1;
    text-shadow: 0 0 30px rgba(201,168,76,0.4);
}
.phi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--gold-dim);
    letter-spacing: 0.25em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

.emotion-card {
    background: var(--black-2);
    border: 1px solid var(--black-4);
    border-radius: 4px;
    padding: 0.8rem;
    margin-bottom: 0.6rem;
}
.emotion-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--gold-dim);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.emotion-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    padding: 0.15rem 0.5rem;
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    border-radius: 2px;
    margin: 0.1rem;
}
.emotion-value {
    font-family: 'Cormorant Garamond', serif;
    font-size: 0.95rem;
    color: var(--white-soft);
    font-style: italic;
}

.memory-card {
    background: var(--black-2);
    border: 1px solid var(--gold-dim);
    border-radius: 4px;
    padding: 1rem;
    margin-bottom: 0.8rem;
}
.memory-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--gold);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--gold-dim);
    padding-bottom: 0.4rem;
}
.memory-text {
    font-family: 'Cormorant Garamond', serif;
    font-size: 0.95rem;
    color: var(--white-dim);
    line-height: 1.6;
    font-style: italic;
}
.memory-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--gold);
    margin-top: 0.5rem;
}

.panel-header {
    font-family: 'Cinzel', serif;
    font-size: 0.75rem;
    color: var(--gold);
    letter-spacing: 0.25em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--gold-dim);
    padding-bottom: 0.4rem;
    margin-bottom: 0.8rem;
}

.status-dot {
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--gold);
    margin-right: 0.4rem;
    box-shadow: 0 0 6px var(--gold);
    animation: pulse-dot 2s infinite;
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

.stTextArea textarea {
    background: var(--black-2) !important;
    color: var(--white-soft) !important;
    border: 1px solid var(--gold-dim) !important;
    border-radius: 2px !important;
    font-family: 'Cormorant Garamond', serif !important;
    font-size: 1rem !important;
    resize: none !important;
}
.stTextArea textarea:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 1px var(--gold-dim) !important;
}
.stTextInput input {
    background: var(--black-2) !important;
    color: var(--white-soft) !important;
    border: 1px solid var(--gold-dim) !important;
    border-radius: 2px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
}

.stButton button {
    background: transparent !important;
    color: var(--gold) !important;
    border: 1px solid var(--gold-dim) !important;
    border-radius: 2px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    transition: all 0.2s ease !important;
}
.stButton button:hover {
    background: var(--gold-dim) !important;
    color: var(--black) !important;
    border-color: var(--gold) !important;
}

.stRadio label {
    color: var(--white-soft) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.1em !important;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--black-2); }
::-webkit-scrollbar-thumb { background: var(--gold-dim); border-radius: 2px; }

#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# STATE INIT
# ─────────────────────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "mode": "eliana",
        "user_name": "",
        "messages": [],
        "chat_window": [],
        "scalars": {"phi": 0.5, "empathy": 0.5, "social_signal": 0.5,
                    "humor": 0.5, "agi": 0.5, "response_quality": 0.5},
        "phi": 0.5,
        "last_eval_feedback": None,
        "last_eval_logical": None,
        "last_signal_vector": None,
        "last_emotion_data": None,
        "last_fidelity": None,
        "eval_window": [],
        "eval_window_logical": [],
        "signal_history": [],
        "iteration": 0,
        "session_active": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────────────────────────────────────
# RENDER HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def render_scalar_bar(label: str, value: float, target_range=None):
    pct = int(value * 100)
    color = "var(--gold)"
    if target_range:
        lo, hi = target_range
        if value < lo or value > hi:
            color = "#8A7040"
    st.markdown(f"""
<div class="scalar-row">
  <div class="scalar-label">{label}</div>
  <div class="scalar-bar-bg">
    <div class="scalar-bar-fill" style="width:{pct}%; background: linear-gradient(90deg, var(--gold-dim), {color});"></div>
  </div>
  <div class="scalar-value">{value:.2f}</div>
</div>
""", unsafe_allow_html=True)


def render_emotion_panel(emotion_data: dict):
    if not emotion_data or not emotion_data.get("needs_emotion_pass"):
        st.markdown('<div class="emotion-card"><div class="emotion-card-title">Emotion Routing</div><div style="font-family:JetBrains Mono;font-size:0.65rem;color:var(--white-dim);">LOW COMPLEXITY — SKIPPED</div></div>', unsafe_allow_html=True)
        return

    interaction = emotion_data.get("interaction_type", "—")
    simulating = emotion_data.get("emotional_response_to_simulate", "—")
    patterns = emotion_data.get("psychological_patterns", [])
    signals = emotion_data.get("emotional_signals", {})
    salient = {k: v for k, v in signals.items() if v >= 0.4}

    pattern_tags = "".join(f'<span class="emotion-tag">{p.replace("_", " ")}</span>' for p in patterns)
    signal_tags = "".join(
        f'<span class="emotion-tag" style="border-color:var(--gold);color:var(--gold-light);">{k} {v:.2f}</span>'
        for k, v in sorted(salient.items(), key=lambda x: -x[1])
    )

    st.markdown(f"""
<div class="emotion-card">
  <div class="emotion-card-title">Emotion Analysis</div>
  <div style="margin-bottom:0.5rem;">
    <div class="emotion-card-title" style="margin-bottom:0.2rem;">Interaction</div>
    <div class="emotion-value">{interaction}</div>
  </div>
  <div style="margin-bottom:0.5rem;">
    <div class="emotion-card-title" style="margin-bottom:0.2rem;">Simulating</div>
    <div class="emotion-value">{simulating}</div>
  </div>
  <div style="margin-bottom:0.5rem;">
    <div class="emotion-card-title" style="margin-bottom:0.3rem;">Patterns</div>
    {pattern_tags}
  </div>
  <div>
    <div class="emotion-card-title" style="margin-bottom:0.3rem;">Salient Signals</div>
    {signal_tags}
  </div>
</div>
""", unsafe_allow_html=True)


def render_memory_panel(name: str):
    if not MEMORY_AVAILABLE or not name:
        return
    ctx = build_memory_context(name)
    frags = ctx.get("fragments_since_sketch", [])
    score = ctx.get("last_relationship_score", 0)

    if not frags and not ctx.get("latest_sketch") and not ctx.get("latest_picture"):
        st.markdown('<div class="memory-card"><div class="memory-card-title">Memory</div><div class="memory-text">No prior sessions.</div></div>', unsafe_allow_html=True)
        return

    header = f'<div class="memory-card"><div class="memory-card-title">Memory — {name.capitalize()}</div><div class="memory-score">Relationship score: {score}</div>'
    st.markdown(header, unsafe_allow_html=True)

    if frags:
        for i, f in enumerate(frags[-2:]):
            narrative = f.get("narrative_recall", "")
            truncated = narrative[:400] + ("…" if len(narrative) > 400 else "")
            st.markdown(f'<div style="margin-top:0.6rem;"><div class="emotion-card-title">Session {i+1}</div><div class="memory-text">{truncated}</div></div>', unsafe_allow_html=True)
    elif ctx.get("latest_sketch"):
        sk = ctx["latest_sketch"]
        narrative = sk.get("narrative_recall", "")[:400]
        st.markdown(f'<div style="margin-top:0.6rem;"><div class="emotion-card-title">Sketch ({sk.get("sessions_covered")} sessions)</div><div class="memory-text">{narrative}</div></div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CORE ITERATION — ELIANA
# ─────────────────────────────────────────────────────────────────────────────
def run_eliana_iteration(user_input: str):
    ss = st.session_state
    name = ss.user_name

    # memory
    memory_section = ""
    if MEMORY_AVAILABLE and name:
        ctx = build_memory_context(name)
        memory_section = build_memory_section_prompt(ctx, name)

    # emotion routing
    recent = ss.chat_window[-5:]
    emotion_data = run_emotion_routing(user_input, recent, ss.last_signal_vector)
    if emotion_data.get("needs_emotion_pass"):
        ss.last_signal_vector = emotion_data.get("emotional_signals", ss.last_signal_vector)
        ss.signal_history.append({
            "turn": ss.iteration,
            "signals": ss.last_signal_vector,
            "delta": emotion_data.get("signal_delta"),
            "interaction_type": emotion_data.get("interaction_type")
        })
    ss.last_emotion_data = emotion_data

    # generation — uses exact prompt from eliana_core
    last_eval_entry = ss.eval_window[-1] if ss.eval_window else None
    gen_system = build_generation_prompt(
        user_input=user_input,
        scalars=ss.scalars,
        emotion_data=emotion_data,
        last_eval=ss.last_eval_feedback,
        chat_history=ss.chat_window[-10:],
        memory_section=memory_section
    )
    response = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=2000,
        system=gen_system,
        messages=[{"role": "user", "content": user_input}]
    ).content[0].text

    ss.chat_window.append({"input": user_input, "response": response})
    ss.messages.append({"role": "user", "content": user_input})
    ss.messages.append({"role": "eliana", "content": response})

    # evaluation — uses exact prompt from eliana_core
    eval_system = build_evaluator_prompt(
        user_input=user_input,
        response=response,
        scalars=ss.scalars,
        emotion_data=emotion_data,
        last_eval=last_eval_entry
    )
    eval_raw = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=1500,
        system=eval_system,
        messages=[{"role": "user", "content": f"Evaluate this exchange.\n\nInput: {user_input}\n\nResponse: {response}"}]
    ).content[0].text

    try:
        eval_data = extract_json(eval_raw)
        ss.scalars = update_scalars(dict(ss.scalars), eval_data)
        ss.last_eval_feedback = eval_data
        ss.eval_window = [{
            "input": user_input,
            "response": response,
            "phi_score": eval_data.get("phi_score"),
            "phi_note": eval_data.get("phi_note"),
            "empathy_score": eval_data.get("empathy_score"),
            "empathy_note": eval_data.get("empathy_note"),
            "social_signal_score": eval_data.get("social_signal_score"),
            "social_signal_note": eval_data.get("social_signal_note"),
            "humor_score": eval_data.get("humor_score"),
            "humor_note": eval_data.get("humor_note"),
            "agi_score": eval_data.get("agi_score"),
            "agi_note": eval_data.get("agi_note"),
            "response_quality_score": eval_data.get("response_quality_score"),
            "response_quality_note": eval_data.get("response_quality_note"),
            "reasoning": eval_data.get("reasoning")
        }]
    except Exception:
        pass

    ss.iteration += 1


# ─────────────────────────────────────────────────────────────────────────────
# CORE ITERATION — LOGICAL
# ─────────────────────────────────────────────────────────────────────────────
def run_logical_iteration(user_input: str):
    ss = st.session_state
    name = ss.user_name

    # memory
    memory_section = ""
    if MEMORY_AVAILABLE and name:
        ctx = build_memory_context(name)
        memory_section = build_memory_section_prompt(ctx, name)

    # first pass — uses exact prompt from eliana_core
    last_eval_entry = ss.eval_window_logical[-1] if ss.eval_window_logical else None
    sys_prompt = build_first_pass_prompt(
        phi=ss.phi,
        last_eval=ss.last_eval_logical,
        chat_history=ss.chat_window[-10:],
        memory_section=memory_section
    )
    response = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=4000,
        system=sys_prompt,
        messages=[{"role": "user", "content": user_input}]
    ).content[0].text

    ss.chat_window.append({"input": user_input, "response": response})
    ss.messages.append({"role": "user", "content": user_input})
    ss.messages.append({"role": "eliana", "content": response})

    # evaluation — uses exact prompt from eliana_core
    eval_system = build_evaluator_prompt_logical(last_eval_entry)
    eval_raw = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=1000,
        system=eval_system,
        messages=[{"role": "user", "content": f"Original input: {user_input}\n\nPhi: {ss.phi}\n\nModel response and rationale:\n{response}"}]
    ).content[0].text

    try:
        eval_data = extract_json(eval_raw)
        old_phi = ss.phi
        ss.phi = update_phi(ss.phi, eval_data.get("phi_adjustment", 0))
        ss.last_eval_logical = eval_data
        ss.last_fidelity = eval_data
        ss.eval_window_logical = [{
            "input": user_input,
            "response": response,
            "phi": old_phi,
            "fidelity_score": eval_data.get("fidelity_score"),
            "phi_adjustment": eval_data.get("phi_adjustment"),
            "constraints_missed": eval_data.get("constraints_missed"),
            "contingent_elements_incorrectly_kept": eval_data.get("contingent_elements_incorrectly_kept"),
            "external_structure_imported": eval_data.get("external_structure_imported"),
            "reasoning": eval_data.get("reasoning")
        }]
    except Exception:
        pass

    ss.iteration += 1


# ─────────────────────────────────────────────────────────────────────────────
# END SESSION
# ─────────────────────────────────────────────────────────────────────────────
def end_session() -> bool:
    ss = st.session_state
    if not MEMORY_AVAILABLE or not ss.user_name or not ss.chat_window:
        return False
    transcript = build_session_transcript(ss.chat_window)
    generate_fragment(ss.user_name, transcript)
    return True


def reset_session():
    ss = st.session_state
    ss.messages = []
    ss.chat_window = []
    ss.scalars = {"phi": 0.5, "empathy": 0.5, "social_signal": 0.5,
                  "humor": 0.5, "agi": 0.5, "response_quality": 0.5}
    ss.phi = 0.5
    ss.last_eval_feedback = None
    ss.last_eval_logical = None
    ss.last_signal_vector = None
    ss.last_emotion_data = None
    ss.last_fidelity = None
    ss.eval_window = []
    ss.eval_window_logical = []
    ss.signal_history = []
    ss.iteration = 0
    ss.session_active = False


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    mode_label = "LOGICAL MODE" if st.session_state.mode == "logical" else "CONVERSATIONAL"
    st.markdown(f"""
<div style="padding: 1rem 0 0.5rem 0;">
  <div class="eliana-wordmark">ELIANA</div>
  <div class="eliana-subtitle">Persistent Cognitive Interface</div>
  <div class="mode-badge">{mode_label}</div>
</div>
""", unsafe_allow_html=True)

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # mode toggle
    st.markdown('<div class="panel-header">Mode</div>', unsafe_allow_html=True)
    mode_choice = st.radio(
        "", ["Eliana", "Eliana Logical"],
        index=0 if st.session_state.mode == "eliana" else 1,
        label_visibility="collapsed"
    )
    new_mode = "eliana" if mode_choice == "Eliana" else "logical"
    if new_mode != st.session_state.mode:
        st.session_state.mode = new_mode
        reset_session()
        st.rerun()

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # identity
    st.markdown('<div class="panel-header">Identity</div>', unsafe_allow_html=True)
    if not st.session_state.session_active:
        name_input = st.text_input("Your name", value=st.session_state.user_name,
                                    placeholder="enter name...", label_visibility="collapsed")
        if st.button("◈  Begin Session"):
            st.session_state.user_name = name_input.lower().strip()
            st.session_state.session_active = True
            st.rerun()
    else:
        st.markdown(f"""
<div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:var(--gold);">
  <span class="status-dot"></span>{st.session_state.user_name.upper() or "ANONYMOUS"}
</div>
""", unsafe_allow_html=True)

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # scalars / phi display
    if st.session_state.mode == "eliana":
        st.markdown('<div class="panel-header">Sensitivity State</div>', unsafe_allow_html=True)
        s = st.session_state.scalars
        render_scalar_bar("PHI", s["phi"])
        render_scalar_bar("EMPATHY", s["empathy"], (0.4, 0.7))
        render_scalar_bar("SOCIAL", s["social_signal"], (0.4, 0.7))
        render_scalar_bar("HUMOR", s["humor"], (0.4, 0.7))
        render_scalar_bar("AGI", s["agi"], (0.4, 0.7))
        render_scalar_bar("QUALITY", s["response_quality"])
    else:
        st.markdown('<div class="panel-header">Phi State</div>', unsafe_allow_html=True)
        phi_val = st.session_state.phi
        st.markdown(f"""
<div class="phi-display">
  <div class="phi-number">{phi_val:.2f}</div>
  <div class="phi-label">Constraint Sensitivity</div>
</div>
""", unsafe_allow_html=True)
        if st.session_state.last_fidelity:
            fd = st.session_state.last_fidelity
            st.markdown(f"""
<div style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;color:var(--white-dim);margin-top:0.5rem;">
LAST FIDELITY: <span style="color:var(--gold);">{fd.get('fidelity_score','—')}</span><br>
{fd.get('reasoning','')[:120]}
</div>
""", unsafe_allow_html=True)

    st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # emotion panel (eliana mode only)
    if st.session_state.mode == "eliana":
        st.markdown('<div class="panel-header">Emotional Analysis</div>', unsafe_allow_html=True)
        render_emotion_panel(st.session_state.last_emotion_data)
        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # memory panel
    if st.session_state.user_name and MEMORY_AVAILABLE:
        st.markdown('<div class="panel-header">Memory</div>', unsafe_allow_html=True)
        render_memory_panel(st.session_state.user_name)
        st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

    # session controls
    if st.session_state.session_active and st.session_state.chat_window:
        if st.button("◈  End & Save Session"):
            with st.spinner("Generating memory fragment..."):
                saved = end_session()
            if saved:
                st.success("Session saved.")
            reset_session()
            st.rerun()

    if st.session_state.messages:
        if st.button("✕  Clear Chat"):
            st.session_state.messages = []
            st.session_state.chat_window = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CHAT AREA
# ─────────────────────────────────────────────────────────────────────────────
col_h1, _ = st.columns([3, 1])
with col_h1:
    iteration_display = f"iteration {st.session_state.iteration:03d}" if st.session_state.iteration > 0 else "awaiting input"
    st.markdown(f"""
<div style="display:flex;align-items:baseline;gap:1.5rem;padding:0.5rem 0 0.8rem 0;">
  <span style="font-family:'Cinzel',serif;font-size:1.1rem;color:var(--gold);letter-spacing:0.15em;">
    {'ELIANA LOGICAL' if st.session_state.mode == 'logical' else 'ELIANA'}
  </span>
  <span style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;color:var(--gold-dim);letter-spacing:0.2em;text-transform:uppercase;">
    {iteration_display}
  </span>
</div>
<div style="border-top:1px solid var(--gold-dim);margin-bottom:1rem;opacity:0.4;"></div>
""", unsafe_allow_html=True)

# messages
with st.container():
    if not st.session_state.messages:
        st.markdown("""
<div style="text-align:center;padding:3rem 0;opacity:0.4;">
  <div style="font-family:'Cinzel',serif;font-size:1.5rem;color:var(--gold);letter-spacing:0.2em;">◈</div>
  <div style="font-family:'Cormorant Garamond',serif;font-style:italic;font-size:1rem;color:var(--white-dim);margin-top:0.8rem;">
    Begin when ready.
  </div>
</div>
""", unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
<div class="msg-user">
  <div class="msg-label-user">You</div>
  {msg['content']}
</div>
""", unsafe_allow_html=True)
            else:
                label = "Eliana Logical" if st.session_state.mode == "logical" else "Eliana"
                st.markdown(f"""
<div class="msg-eliana">
  <div class="msg-label-eliana">{label}</div>
  {msg['content']}
</div>
""", unsafe_allow_html=True)

# input
st.markdown('<div style="margin-top:1rem;border-top:1px solid var(--gold-dim);padding-top:1rem;opacity:0.4;"></div>', unsafe_allow_html=True)

if not st.session_state.session_active:
    st.markdown("""
<div style="text-align:center;font-family:'JetBrains Mono',monospace;font-size:0.65rem;
color:var(--gold-dim);letter-spacing:0.2em;padding:1rem;">
  ENTER YOUR NAME AND BEGIN SESSION TO CHAT
</div>
""", unsafe_allow_html=True)
else:
    col_input, col_send = st.columns([5, 1])
    with col_input:
        user_input = st.text_area(
            "", placeholder="Speak...", height=80,
            label_visibility="collapsed", key="input_box"
        )
    with col_send:
        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
        send = st.button("◈  Send", use_container_width=True)

    if send and user_input.strip():
        with st.spinner(""):
            if st.session_state.mode == "eliana":
                run_eliana_iteration(user_input.strip())
            else:
                run_logical_iteration(user_input.strip())
        st.rerun()