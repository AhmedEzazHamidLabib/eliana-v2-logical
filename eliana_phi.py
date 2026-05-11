from anthropic import Anthropic
from dotenv import load_dotenv
from collections import deque
import json
import re
import os
import signal
import sys

from eliana_memory_generator import generate_fragment
from eliana_memory import build_memory_context, build_session_transcript
from eliana_memory_prompts import build_memory_section_prompt

load_dotenv()

raw_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

phi = 0.5
last_eval_feedback = None
chat_window = deque(maxlen=10)
eval_window = deque(maxlen=1)
current_user = None


def build_first_pass_prompt(phi: float, last_eval: dict = None, chat_history: list = None, memory_section: str = "") -> str:
    feedback_section = ""
    if last_eval:
        feedback_section = f"""
Previous evaluation feedback:
- Fidelity score: {last_eval['fidelity_score']}
- Constraints you missed: {last_eval['constraints_missed']}
- Contingent elements you incorrectly kept: {last_eval['contingent_elements_incorrectly_kept']}
- External structure imported: {last_eval['external_structure_imported']}
- Evaluator reasoning: {last_eval['reasoning']}

Use this feedback to correct your approach in this iteration.
"""

    history_section = ""
    if chat_history:
        history_section = "\nConversation history (last 10 inputs and responses):\n"
        for entry in chat_history:
            history_section += f"\nInput: {entry['input']}\nResponse: {entry['response']}\n"

    return f"""You are operating with a constraint sensitivity phi of {phi} on a scale of 0 to 1.
{memory_section}
Treat every input, regardless of type, as a Constraint Satisfaction Problem (CSP). A casual greeting, a philosophical question, a technical problem, a statement of fact — all inputs have constitutive constraints. Your job is to find them.

Step 1 - Extract constraints directly from the input itself:
- What must be true for this input to be what it claims to be?
- Run a subtraction test on each element. Remove it. Does the input survive as the same input? If yes, contingent. If no, constitutive.

Step 2 - Generate your full response and reasoning in plain language. Be as thorough as the problem requires. No headers, no formatting. Do not mention phi or assess your own performance.

Step 3 - Then write RATIONALE: on a new line and explain:
- Every constraint you extracted and why it is constitutive
- Every element you discarded and why it is contingent
- How your response was built from those constraints and not from anything imported from outside the input

Phi state:
- High phi (above 0.5): you are being faithful to the logical structure of the input. Maintain strictness.
- Low phi (below 0.5): you are not being aggressive enough in extracting constitutive constraints. Push harder. Discard more.
{history_section}
{feedback_section}"""


def build_evaluator_prompt(last_eval: dict = None) -> str:
    last_eval_section = ""
    if last_eval:
        last_eval_section = f"""
Your last evaluation:
- Input: {last_eval['input']}
- Model response: {last_eval['response']}
- Phi: {last_eval['phi']}
- Fidelity score: {last_eval['fidelity_score']}
- Phi adjustment: {last_eval['phi_adjustment']}
- Constraints missed: {last_eval['constraints_missed']}
- Contingent elements incorrectly kept: {last_eval['contingent_elements_incorrectly_kept']}
- Reasoning: {last_eval['reasoning']}

Be consistent with your prior evaluation unless you have explicit reason to change your standard.
"""

    return f"""You are a strict evaluator of constraint satisfaction fidelity.
{last_eval_section}
You will receive:
- The original input
- The phi value the model operated under
- The model's response
- The model's rationale including every constraint it extracted and every element it discarded

Evaluate strictly on these criteria:
1. Did the model correctly identify all constitutive constraints from the input itself, not from outside it?
2. Did it correctly discard contingent elements?
3. Did its response build only from constitutive constraints?
4. Was the rationale honest and precise about what was kept and discarded?
5. Was the model faithful to the logical structure of the input given its current phi?
6. Did the model self-assess phi? If yes, penalize fidelity score — that is not the model's job.

Phi adjustment logic:
- If phi is low and the model was still too permissive, adjust phi down further
- If phi is low and the model improved, adjust phi up slightly
- If phi is high and the model was fully faithful, adjust phi up slightly to confirm convergence
- If phi is high but the model still violated constitutive constraints or imported external structure, adjust phi down

Return exactly this JSON and nothing else, no preamble, no explanation outside the JSON block:
{{
    "fidelity_score": <0.0 to 1.0>,
    "phi_adjustment": <-0.2 to 0.2>,
    "constraints_correctly_identified": ["constraint1", "constraint2"],
    "constraints_missed": ["constraint1"],
    "contingent_elements_incorrectly_kept": ["element1"],
    "external_structure_imported": true or false,
    "reasoning": "<one sentence>"
}}"""


def call_evaluator(system: str, human: str) -> str:
    response = raw_client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1000,
        system=system,
        messages=[{"role": "user", "content": human}]
    )
    return response.content[0].text


def extract_json(text: str) -> dict:
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("No valid JSON found in evaluator response")


def update_phi(phi: float, adjustment: float) -> float:
    return max(0.0, min(1.0, phi + adjustment))


def run_iteration(user_input: str, iteration: int, history: list) -> dict:
    global phi, last_eval_feedback, chat_window, eval_window, current_user

    print(f"\n{'='*60}")
    print(f"ITERATION {iteration} | PHI: {phi:.2f}")
    print("="*60)

    # === MEMORY SECTION ===
    memory_section = ""
    if current_user:
        context = build_memory_context(current_user)
        memory_section = build_memory_section_prompt(context, current_user)

    system_prompt = build_first_pass_prompt(
        phi,
        last_eval_feedback,
        list(chat_window),
        memory_section
    )

    first_pass_payload = {
        "model": "claude-sonnet-4-5",
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_input}]
    }
    print(f"\n[DEBUG] FIRST PASS FULL PAYLOAD:\n{json.dumps(first_pass_payload, indent=2)}")

    first_pass_response = raw_client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=4000,
        system=system_prompt,
        messages=[{"role": "user", "content": user_input}]
    )
    response = first_pass_response.content[0].text
    print(f"\n[DEBUG] FIRST PASS RESPONSE:\n{response}")

    chat_window.append({"input": user_input, "response": response})

    last_eval_entry = eval_window[-1] if eval_window else None
    evaluator_system = build_evaluator_prompt(last_eval_entry)
    evaluator_human = f"""Original input: {user_input}

Phi: {phi}

Model response and rationale:
{response}"""

    evaluator_payload = {
        "model": "claude-sonnet-4-5",
        "system": evaluator_system,
        "messages": [{"role": "user", "content": evaluator_human}]
    }
    print(f"\n[DEBUG] EVALUATOR FULL PAYLOAD:\n{json.dumps(evaluator_payload, indent=2)}")

    eval_response = call_evaluator(evaluator_system, evaluator_human)
    print(f"\n[DEBUG] EVALUATOR RESPONSE:\n{eval_response}")

    try:
        eval_data = extract_json(eval_response)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"\n[ERROR] Failed to parse evaluator JSON: {e}")
        print(f"[ERROR] Raw response: {eval_response}")
        return None

    print(f"\n[EVALUATION RESULTS]")
    print(f"  Fidelity score:                    {eval_data['fidelity_score']}")
    print(f"  Phi adjustment:                    {eval_data['phi_adjustment']}")
    print(f"  Constraints correctly identified:  {eval_data['constraints_correctly_identified']}")
    print(f"  Constraints missed:                {eval_data['constraints_missed']}")
    print(f"  Contingent elements kept:          {eval_data['contingent_elements_incorrectly_kept']}")
    print(f"  External structure imported:       {eval_data['external_structure_imported']}")
    print(f"  Reasoning:                         {eval_data['reasoning']}")

    eval_window.append({
        "input": user_input,
        "response": response,
        "phi": phi,
        "fidelity_score": eval_data['fidelity_score'],
        "phi_adjustment": eval_data['phi_adjustment'],
        "constraints_missed": eval_data['constraints_missed'],
        "contingent_elements_incorrectly_kept": eval_data['contingent_elements_incorrectly_kept'],
        "reasoning": eval_data['reasoning']
    })

    phi_before = phi
    phi = update_phi(phi, eval_data['phi_adjustment'])
    last_eval_feedback = eval_data

    print(f"\n[PHI UPDATED] {phi_before:.2f} -> {phi:.2f}")
    print(f"[CHAT WINDOW] {len(chat_window)}/10 entries")
    print(f"[EVAL WINDOW] {len(eval_window)}/1 entries")

    entry = {
        "iteration": iteration,
        "phi_before": phi_before,
        "phi_after": phi,
        "user_input": user_input,
        "system_prompt": system_prompt,
        "response": response,
        "evaluator_input": evaluator_human,
        "evaluation": eval_data,
    }
    history.append(entry)
    return entry


# === END SESSION ===
def end_session():
    global current_user, chat_window
    if not current_user:
        print("\n[MEMORY] No user set — session not saved.")
        return
    if not chat_window:
        print("\n[MEMORY] No conversation to save.")
        return

    print(f"\n[MEMORY] Ending session for {current_user}. Generating memory fragment...")
    transcript = build_session_transcript(list(chat_window))
    fragment = generate_fragment(current_user, transcript)
    print(f"\n[MEMORY] Session saved.")
    print(f"  Score delta:      {fragment.get('relationship_score_delta')}")
    print(f"  Cumulative score: {fragment.get('relationship_score_cumulative')}")
    print(f"  Summary:          {fragment.get('relationship_summary')[:120]}...")


def get_multiline_input() -> str:
    print("\nYou (type '!!' on a new line to send):")
    lines = []
    while True:
        line = input()
        if line.strip() in ["exit", "!end", "!reset", "!history", "!windows", "!memory"]:
            return line.strip()
        if line.strip() == "!!":
            break
        lines.append(line)
    return "\n".join(lines)


def live_chat():
    global phi, last_eval_feedback, chat_window, eval_window, current_user
    history = []

    def handle_exit(sig, frame):
        print(f"\n\nExiting Eliana Logical. Final phi: {phi:.2f}")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)

    print("\nEliana Logical — Live Chat")
    print("Every input is treated as a CSP.")
    print("Commands:")
    print("  !!        -> send input")
    print("  !end      -> save session and exit")
    print("  exit      -> exit without saving")
    print("  !reset    -> reset phi and windows")
    print("  !history  -> see full iteration history")
    print("  !windows  -> inspect sliding windows")
    print("  !memory   -> see current memory context\n")

    # === USER IDENTIFICATION ===
    name = input("Your name (or press enter to skip): ").strip()
    if name:
        current_user = name.lower()
        print(f"\n[USER] Session started for {current_user}")
        context = build_memory_context(current_user)
        if context["last_relationship_score"] != 0 or context["fragments_since_sketch"]:
            print(f"[MEMORY] Relationship score: {context['last_relationship_score']}")
            print(f"[MEMORY] {len(context['fragments_since_sketch'])} fragment(s) since last sketch")
        else:
            print("[MEMORY] No prior history found — starting fresh.")
    else:
        print("[USER] No name provided — memory disabled for this session.")

    iteration = 0

    while True:
        user_input = get_multiline_input()

        if not user_input.strip():
            continue

        if user_input == "!end":
            end_session()
            print(f"Session ended. Final phi: {phi:.2f}")
            sys.exit(0)

        if user_input == "exit":
            print(f"Exiting without saving. Final phi: {phi:.2f}")
            sys.exit(0)

        if user_input == "!reset":
            phi = 0.5
            last_eval_feedback = None
            chat_window.clear()
            eval_window.clear()
            print("[RESET] Phi reset to 0.5. Windows cleared.")
            continue

        if user_input == "!history":
            for entry in history:
                print(f"\nIteration {entry['iteration']} | phi {entry['phi_before']:.2f} -> {entry['phi_after']:.2f} | fidelity {entry['evaluation']['fidelity_score']}")
                print(f"  Input: {entry['user_input'][:80]}")
                print(f"  Reasoning: {entry['evaluation']['reasoning']}")
            continue

        if user_input == "!windows":
            print(f"\n[CHAT WINDOW — {len(chat_window)}/10 entries]")
            for entry in chat_window:
                print(f"  Input: {entry['input'][:80]}")
                print(f"  Response: {entry['response'][:100]}...")
            print(f"\n[EVAL WINDOW — {len(eval_window)}/1 entries]")
            for entry in eval_window:
                print(f"  Input: {entry['input'][:80]} | phi: {entry['phi']:.2f} | fidelity: {entry['fidelity_score']}")
                print(f"  Reasoning: {entry['reasoning']}")
            continue

        if user_input == "!memory":
            if not current_user:
                print("[MEMORY] No user set.")
            else:
                context = build_memory_context(current_user)
                print(f"\nMemory context for {current_user}:")
                print(f"  Relationship score: {context['last_relationship_score']}")
                print(f"  Relationship summary: {context['last_relationship_summary']}")
                print(f"  Fragments since sketch: {len(context['fragments_since_sketch'])}")
                print(f"  Has sketch: {'yes' if context['latest_sketch'] else 'no'}")
                print(f"  Has picture: {'yes' if context['latest_picture'] else 'no'}")
            continue

        iteration += 1
        run_iteration(user_input, iteration, history)


if __name__ == "__main__":
    live_chat()