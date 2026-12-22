from pathlib import Path
from datetime import datetime
import json
import threading


class PreferenceStore:
    def __init__(self):
        self.items = []
        self.lock = threading.Lock()
        self.output_dir = Path(__file__).resolve().parent.parent / "exports"
        self.output_dir.mkdir(exist_ok=True)

    def add(self, item):
        with self.lock:
            item = dict(item)
            item["timestamp"] = datetime.now().isoformat(timespec="seconds")
            self.items.append(item)
            count = len(self.items)
        return {"ok": True, "count": count}

    def summary(self):
        with self.lock:
            return {"count": len(self.items), "items": list(self.items)}

    def export_jsonl(self):
        path = self.output_dir / "preferences.jsonl"
        with self.lock:
            with path.open("w", encoding="utf-8") as handle:
                for item in self.items:
                    handle.write(json.dumps({
                        "prompt": item["prompt"],
                        "chosen": item["chosen"],
                        "rejected": item["rejected"],
                    }, ensure_ascii=False) + "\n")
        return path

    def export_markdown(self):
        path = self.output_dir / "session_report.md"
        with self.lock:
            lines = [
                "# AlignStudio Oturum Raporu",
                f"\n- Tarih: {datetime.now().isoformat(timespec='seconds')}",
                "- Seed: 42",
                f"- Tercih sayısı: {len(self.items)}",
                "\n## Tercihler",
            ]
            for i, item in enumerate(self.items, 1):
                lines += [
                    f"\n### {i}",
                    f"\n**Prompt:**\n\n{item['prompt']}",
                    f"\n**Chosen:**\n\n{item['chosen']}",
                    f"\n**Rejected:**\n\n{item['rejected']}",
                    f"\n**Modeller:** {item.get('model_a')} / {item.get('model_b')}",
                ]
        path.write_text("\n".join(lines), encoding="utf-8")
        return path


preference_store = PreferenceStore()
