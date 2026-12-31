"""Create a silent, self-contained album and a sample reply for local practice."""
import json
from pathlib import Path
import wave


def create(root: Path):
    album = root / "music" / "Sample"
    album.mkdir(parents=True)
    with wave.open(str(album / "demo.wav"), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(8 * 16000 * 2))
    lines = ["時計台の窓がひらく", "青い切手を一枚ください"]
    text = "[ti:時計台]\n[00:01.00]" + lines[0] + "\n[00:04.00]" + lines[1] + "\n"
    (album / "demo.lrc").write_text(text, encoding="utf-8")
    reply = {
        "song_id": "S001", "status": "ok", "pre_tier": "solo",
        "metadata": {"artists": ["Sample"]}, "opening": {"first_src": 2, "review": False},
        "removed_lines": [{"src": 1, "reason": "tag"}],
        "lines": [{"src": n, "text": line, "singers": ["Sample"], "ruby": [],
                   "bg": False, "bg_spans": [], "translation": None}
                  for n, line in enumerate(lines, 2)],
    }
    (root / "batch_01_cleaned.txt").write_text(json.dumps([reply], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    create(Path("runs/demo"))
