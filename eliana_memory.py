import json
import os

from eliana_relationship import get_user_dir, ensure_user_dir


def load_json(path: str, default) -> any:
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default


def save_json(path: str, data: any):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_fragments(name: str) -> list:
    path = os.path.join(get_user_dir(name), "memory_fragments.json")
    return load_json(path, [])


def save_fragments(name: str, fragments: list):
    path = os.path.join(ensure_user_dir(name), "memory_fragments.json")
    save_json(path, fragments)


def load_sketches(name: str) -> list:
    path = os.path.join(get_user_dir(name), "memory_sketches.json")
    return load_json(path, [])


def save_sketches(name: str, sketches: list):
    path = os.path.join(ensure_user_dir(name), "memory_sketches.json")
    save_json(path, sketches)


def load_pictures(name: str) -> list:
    path = os.path.join(get_user_dir(name), "memory_pictures.json")
    return load_json(path, [])


def save_pictures(name: str, pictures: list):
    path = os.path.join(ensure_user_dir(name), "memory_pictures.json")
    save_json(path, pictures)


def build_memory_context(name: str) -> dict:
    fragments = load_fragments(name)
    sketches = load_sketches(name)
    pictures = load_pictures(name)

    latest_picture = pictures[-1] if pictures else None
    latest_sketch = sketches[-1] if sketches else None

    sketch_count = len(sketches)
    fragments_since_sketch = fragments[sketch_count * 5:] if sketch_count > 0 else fragments

    last_summary = "No relationship established yet."
    last_score = 0

    if fragments:
        last_summary = fragments[-1].get("relationship_summary", last_summary)
        last_score = fragments[-1].get("relationship_score_cumulative", last_score)
    elif sketches:
        last_summary = sketches[-1].get("relationship_summary", last_summary)
        last_score = sketches[-1].get("relationship_score_cumulative", last_score)
    elif pictures:
        last_summary = pictures[-1].get("relationship_summary", last_summary)
        last_score = pictures[-1].get("relationship_score_cumulative", last_score)

    return {
        "latest_picture": latest_picture,
        "latest_sketch": latest_sketch,
        "fragments_since_sketch": fragments_since_sketch,
        "last_relationship_summary": last_summary,
        "last_relationship_score": last_score
    }


def build_session_transcript(chat_window: list) -> str:
    transcript = ""
    for entry in chat_window:
        transcript += f"\nUser: {entry['input']}\nEliana: {entry['response']}\n"
    return transcript.strip()