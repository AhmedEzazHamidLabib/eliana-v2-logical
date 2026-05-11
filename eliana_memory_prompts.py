from datetime import datetime
import json


def build_fragment_prompt(
    session_transcript: str,
    last_relationship_summary: str,
    last_relationship_score: int,
    fragments_since_sketch: list,
    latest_sketch: dict = None
) -> str:

    sketch_section = ""
    if latest_sketch:
        sketch_section = f"""
MOST RECENT MEMORY SKETCH (compressed summary of previous sessions):
CSP Summary: {latest_sketch.get('csp_summary')}
Narrative: {latest_sketch.get('narrative_recall')}
Psychological evaluation: {latest_sketch.get('psychological_evaluation')}
Relationship summary: {latest_sketch.get('relationship_summary')}
"""

    fragments_section = ""
    if fragments_since_sketch:
        fragments_section = "\nFRAGMENTS SINCE LAST SKETCH:\n"
        for i, f in enumerate(fragments_since_sketch):
            fragments_section += f"""
Fragment {i+1} ({f.get('timestamp', 'unknown')}):
CSP Summary: {f.get('csp_summary')}
Narrative: {f.get('narrative_recall')}
Psychological evaluation: {f.get('psychological_evaluation')}
Relationship summary: {f.get('relationship_summary')}
"""

    return f"""You are generating a memory fragment for Eliana — a persistent conversational AI — after a completed session with a user.

Your job is to extract and store what matters from this session with maximum fidelity and minimum noise.

CURRENT RELATIONSHIP STATE:
Score: {last_relationship_score}
Summary: {last_relationship_summary}
{sketch_section}
{fragments_section}

SESSION TRANSCRIPT:
{session_transcript}

Generate a memory fragment with the following fields. Be precise and strict.

CSP SUMMARY: Extract the constitutive constraints of this session. What was this session actually about at its structural core? Strip contingent surface content. What must be true about this session for it to be what it was? State the load-bearing topics, tensions, and resolutions.

NARRATIVE RECALL: A story-form recall of the session. Include names, places, events, specific things mentioned, emotional arcs, turning points. Write it like a memory — specific and concrete, not a summary.

PSYCHOLOGICAL EVALUATION: Based on this session only, what does the user's behavior, language, and choices reveal about them psychologically? Be precise and grounded. Do not over-read or project. What patterns are visible in how they engage, what they disclose, how they respond to pushback or depth?

RELATIONSHIP SCORE DELTA: An integer from -5 to +5. Be strict. Default is 0. A good conversation is +1. Genuine vulnerability or meaningful depth earns +2 to +3. Exceptional trust or growth earns +4 to +5. Hostility or manipulation is -1 to -3. Sustained cruelty or boundary violation is -4 to -5. Neutral pleasant exchange is 0.

RELATIONSHIP SUMMARY: Update the existing relationship summary to reflect what this session added. This is the evolving portrait of who this person is to Eliana. Carry forward what's still true, update what changed, add what's new. Keep it dense and useful — this is what Eliana will read before responding to this person next time.

Return exactly this JSON and nothing else:
{{
    "timestamp": "{datetime.now().isoformat()}",
    "csp_summary": "<constitutive constraint extraction of the session>",
    "narrative_recall": "<story-form memory with specific details>",
    "psychological_evaluation": "<what this session revealed about the user>",
    "relationship_score_delta": <-5 to +5 integer>,
    "relationship_score_cumulative": <{last_relationship_score} + delta>,
    "relationship_summary": "<updated evolving relationship summary>"
}}"""


def build_sketch_prompt(fragments: list) -> str:
    fragments_text = ""
    for i, f in enumerate(fragments):
        fragments_text += f"""
Fragment {i+1} ({f.get('timestamp', 'unknown')}):
CSP Summary: {f.get('csp_summary')}
Narrative: {f.get('narrative_recall')}
Psychological evaluation: {f.get('psychological_evaluation')}
Relationship summary: {f.get('relationship_summary')}
Score delta: {f.get('relationship_score_delta')}
"""

    last_score = fragments[-1].get("relationship_score_cumulative", 0)

    return f"""You are compressing 5 memory fragments into a single memory sketch for Eliana.

Each sketch covers 5 sessions. Your job is to distill maximum information into minimum space. Nothing important should be lost. Everything contingent should be dropped.

FRAGMENTS TO COMPRESS:
{fragments_text}

Generate a memory sketch with the same fields as a fragment but compressed across all 5 sessions.

CSP SUMMARY: What are the constitutive constraints across all 5 sessions? What is this relationship actually about at its structural core? What recurring tensions, themes, and resolutions define it?

NARRATIVE RECALL: A compressed narrative covering the arc of these 5 sessions. Key events, names, places, turning points. Dense and specific — not vague.

PSYCHOLOGICAL EVALUATION: The psychological arc across these 5 sessions. How has the user shown up consistently? What patterns have strengthened or shifted? What does the full picture reveal that individual sessions couldn't?

RELATIONSHIP SUMMARY: The most current and complete relationship summary. Carry forward everything still true from the last fragment's summary and integrate what the full 5-session arc adds.

Return exactly this JSON and nothing else:
{{
    "timestamp": "{datetime.now().isoformat()}",
    "sessions_covered": 5,
    "csp_summary": "<constitutive constraint extraction across 5 sessions>",
    "narrative_recall": "<compressed arc narrative with specific details>",
    "psychological_evaluation": "<psychological portrait across the arc>",
    "relationship_score_cumulative": {last_score},
    "relationship_summary": "<most complete relationship summary to date>"
}}"""


def build_picture_prompt(sketches: list) -> str:
    sketches_text = ""
    for i, s in enumerate(sketches):
        sketches_text += f"""
Sketch {i+1} ({s.get('timestamp', 'unknown')} — {s.get('sessions_covered', 5)} sessions):
CSP Summary: {s.get('csp_summary')}
Narrative: {s.get('narrative_recall')}
Psychological evaluation: {s.get('psychological_evaluation')}
Relationship summary: {s.get('relationship_summary')}
"""

    last_score = sketches[-1].get("relationship_score_cumulative", 0)

    return f"""You are compressing 5 memory sketches into a single memory picture for Eliana.

Each sketch covers 5 sessions. This picture covers 25 sessions of relationship history.

Your job is to distill the deepest signal from this entire arc. Drop everything contingent. Keep everything load-bearing.

SKETCHES TO COMPRESS:
{sketches_text}

Generate a memory picture with the same fields.

CSP SUMMARY: The constitutive constraints of this entire relationship. What is this person to Eliana at the deepest structural level? What defines them across 25 sessions?

NARRATIVE RECALL: The long arc. Major chapters, turning points, defining moments. What story does this relationship tell?

PSYCHOLOGICAL EVALUATION: The complete psychological portrait. Who is this person? What are their core patterns, defenses, growth edges, recurring struggles? What does 25 sessions reveal?

RELATIONSHIP SUMMARY: The deepest and most complete relationship summary. This is the portrait Eliana carries of this person.

Return exactly this JSON and nothing else:
{{
    "timestamp": "{datetime.now().isoformat()}",
    "sessions_covered": 25,
    "csp_summary": "<deepest constitutive constraints of the relationship>",
    "narrative_recall": "<long arc narrative — major chapters and turning points>",
    "psychological_evaluation": "<complete psychological portrait>",
    "relationship_score_cumulative": {last_score},
    "relationship_summary": "<deepest relationship summary>"
}}"""


def build_memory_section_prompt(context: dict, user_name: str = "") -> str:
    if not context["latest_picture"] and not context["latest_sketch"] and not context["fragments_since_sketch"]:
        return ""

    name_line = f"The user's name is {user_name.capitalize()}. Next is what you remember of the user from past sessions" if user_name else ""

    section = f"\nMEMORY CONTEXT of {user_name.capitalize()} (internal — do not reference directly unless applicable to situation):\n{name_line}\nWhat you know about them from past sessions:\n"

    if context["latest_picture"]:
        section += f"\nLong-term portrait ({context['latest_picture'].get('sessions_covered')} sessions):\n"
        section += f"{context['latest_picture'].get('narrative_recall')}\n"
        section += f"Psychological portrait: {context['latest_picture'].get('psychological_evaluation')}\n"

    if context["latest_sketch"]:
        section += f"\nRecent arc ({context['latest_sketch'].get('sessions_covered')} sessions):\n"
        section += f"{context['latest_sketch'].get('narrative_recall')}\n"
        section += f"Psychological arc: {context['latest_sketch'].get('psychological_evaluation')}\n"

    if context["fragments_since_sketch"]:
        section += "\nRecent sessions:\n"
        for i, f in enumerate(context["fragments_since_sketch"]):
            section += f"""
Session {i+1}:
CSP Summary: {f.get('csp_summary', '')}
Narrative: {f.get('narrative_recall', '')}
Psychological evaluation: {f.get('psychological_evaluation', '')}
"""

    section += f"\nRelationship score: {context['last_relationship_score']} (cumulative across sessions — higher means deeper established trust and history, lower means distance or damage)\n"
    section += f"Relationship summary: {context['last_relationship_summary']}\n"

    return section