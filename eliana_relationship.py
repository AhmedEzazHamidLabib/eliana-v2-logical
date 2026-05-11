import json
import os

USERS_DIR = "users"


def get_user_dir(name: str) -> str:
    return os.path.join(USERS_DIR, name.lower().strip())


def ensure_user_dir(name: str) -> str:
    path = get_user_dir(name)
    os.makedirs(path, exist_ok=True)
    return path


def load_relationship(name: str) -> dict:
    path = os.path.join(get_user_dir(name), "relationship.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {
        "name": name,
        "score": 0,
        "summary": "No relationship established yet."
    }


def save_relationship(name: str, score: int, summary: str):
    path = os.path.join(ensure_user_dir(name), "relationship.json")
    with open(path, "w") as f:
        json.dump({
            "name": name,
            "score": score,
            "summary": summary
        }, f, indent=2)


def get_relationship_score(name: str) -> int:
    return load_relationship(name)["score"]


def get_relationship_summary(name: str) -> str:
    return load_relationship(name)["summary"]