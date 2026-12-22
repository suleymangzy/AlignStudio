from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ADAPTER_NAMES = [
    "Model_SFT-IFD1k",
    "Model_SFT-GP-Strat1k",
    "Model_IFD-GRPO",
    "Model_IFD-DPO",
    "Model_IFD-RDPO",
    "Model_GP-GRPO",
    "Model_GP-DPO",
    "Model_GP-RDPO",
]

CONFIG = {
    "seed": 42,
    "base_model": "Qwen/Qwen2.5-3B",
    "max_new_tokens": 512,
    "temperature": 0.7,
    "profiles": {
        "concise": "Özlü & Hızlı",
        "detailed": "Detaylı & Açıklayıcı",
        "sft": "Ham SFT",
        "rdpo": "Yan Etki/R-DPO",
    },
}


def discover_adapters():
    roots = [
        BASE_DIR / "checkpoints",
        BASE_DIR / "../gp-sft-alignment/outputs/checkpoints",
        BASE_DIR / "../gp-sft-alignment/outputs/alingment",
    ]
    found = {}

    for name in ADAPTER_NAMES:
        candidate = None
        needles = [name]
        if name.startswith("Model_SFT-"):
            suffix = name.replace("Model_SFT-", "")
            needles += [f"sft/{suffix}", f"sft/{suffix}/adapter"]
        elif name.startswith("Model_IFD-"):
            suffix = name.replace("Model_IFD-", "")
            needles += [f"alignment/Model_IFD-{suffix}", f"alingment/Model_IFD-{suffix}",
                        f"Model_IFD-{suffix}", f"IFD-{suffix}"]
        elif name.startswith("Model_GP-"):
            suffix = name.replace("Model_GP-", "")
            needles += [f"alignment/Model_GP-{suffix}", f"alingment/Model_GP-{suffix}",
                        f"Model_GP-{suffix}", f"GP-{suffix}"]

        for root in roots:
            if not root.exists():
                continue
            for needle in needles:
                for path in root.rglob("*"):
                    if not path.is_dir():
                        continue
                    text = str(path).replace("\\", "/")
                    if text.endswith("/" + needle) or text.endswith(needle) or needle in text:
                        if (path / "adapter_config.json").exists() or (path / "adapter_model.safetensors").exists():
                            candidate = path.resolve()
                            break
                if candidate:
                    break
            if candidate:
                break

        found[name] = str(candidate) if candidate else None
    return found
