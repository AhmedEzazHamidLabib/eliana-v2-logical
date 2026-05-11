from anthropic import Anthropic
from dotenv import load_dotenv
import json
import re
import os

from eliana_memory_prompts import build_fragment_prompt, build_sketch_prompt, build_picture_prompt
from eliana_relationship import save_relationship, ensure_user_dir
from eliana_memory import (
    load_fragments, save_fragments,
    load_sketches, save_sketches,
    load_pictures, save_pictures,
    build_memory_context
)

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def extract_json(text: str) -> dict:
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("No valid JSON found in response")


def generate_fragment(name: str, session_transcript: str) -> dict:
    ensure_user_dir(name)
    context = build_memory_context(name)

    prompt = build_fragment_prompt(
        session_transcript=session_transcript,
        last_relationship_summary=context["last_relationship_summary"],
        last_relationship_score=context["last_relationship_score"],
        fragments_since_sketch=context["fragments_since_sketch"],
        latest_sketch=context["latest_sketch"]
    )

    payload = {
        "model": "claude-sonnet-4-5",
        "system": prompt,
        "messages": [{"role": "user", "content": "Generate the memory fragment now."}]
    }
    print(f"\n[MEMORY] Generating fragment for {name}...")
    print(f"\n[DEBUG] FRAGMENT PAYLOAD:\n{json.dumps(payload, indent=2)}")

    raw = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=2000,
        system=prompt,
        messages=[{"role": "user", "content": "Generate the memory fragment now."}]
    ).content[0].text
    print(f"\n[DEBUG] FRAGMENT RESPONSE:\n{raw}")

    fragment = extract_json(raw)

    fragments = load_fragments(name)
    fragments.append(fragment)
    save_fragments(name, fragments)

    save_relationship(
        name,
        fragment["relationship_score_cumulative"],
        fragment["relationship_summary"]
    )

    print(f"\n[MEMORY] Fragment saved. Cumulative score: {fragment['relationship_score_cumulative']}")
    print(f"[MEMORY] Total fragments: {len(fragments)}")

    if len(fragments) % 5 == 0:
        print(f"\n[MEMORY] 5 fragments reached — generating sketch...")
        generate_sketch(name, fragments[-5:])

    return fragment


def generate_sketch(name: str, fragments: list) -> dict:
    prompt = build_sketch_prompt(fragments)

    payload = {
        "model": "claude-sonnet-4-5",
        "system": prompt,
        "messages": [{"role": "user", "content": "Generate the memory sketch now."}]
    }
    print(f"\n[DEBUG] SKETCH PAYLOAD:\n{json.dumps(payload, indent=2)}")

    raw = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=2000,
        system=prompt,
        messages=[{"role": "user", "content": "Generate the memory sketch now."}]
    ).content[0].text
    print(f"\n[DEBUG] SKETCH RESPONSE:\n{raw}")

    sketch = extract_json(raw)

    sketches = load_sketches(name)
    sketches.append(sketch)
    save_sketches(name, sketches)

    print(f"\n[MEMORY] Sketch saved. Total sketches: {len(sketches)}")

    if len(sketches) % 5 == 0:
        print(f"\n[MEMORY] 5 sketches reached — generating picture...")
        generate_picture(name, sketches[-5:])

    return sketch


def generate_picture(name: str, sketches: list) -> dict:
    prompt = build_picture_prompt(sketches)

    payload = {
        "model": "claude-sonnet-4-5",
        "system": prompt,
        "messages": [{"role": "user", "content": "Generate the memory picture now."}]
    }
    print(f"\n[DEBUG] PICTURE PAYLOAD:\n{json.dumps(payload, indent=2)}")

    raw = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=2000,
        system=prompt,
        messages=[{"role": "user", "content": "Generate the memory picture now."}]
    ).content[0].text
    print(f"\n[DEBUG] PICTURE RESPONSE:\n{raw}")

    picture = extract_json(raw)

    pictures = load_pictures(name)
    pictures.append(picture)
    save_pictures(name, pictures)

    print(f"\n[MEMORY] Picture saved. Total pictures: {len(pictures)}")

    return picture