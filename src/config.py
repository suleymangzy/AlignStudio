from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-3B"
SEED = 42
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9

ADAPTER_NAMES = (
    "Model_IFD-GRPO",
    "Model_IFD-DPO",
    "Model_IFD-RDPO",
    "Model_GP-GRPO",
    "Model_GP-DPO",
    "Model_GP-RDPO",
)


def discover_adapters():
    roots = (
        BASE_DIR / "checkpoints",
        BASE_DIR.parent / "gp-sft-alignment" / "outputs" / "checkpoints",
        BASE_DIR.parent / "gp-sft-alingment" / "outputs" / "checkpoints",
    )
    found = {}
    for name in ADAPTER_NAMES:
        found[name] = None
        for root in roots:
            for directory in ("alignment", "alingment", ""):
                parent = root / directory / name
                for path in (parent / "adapter", parent):
                    has_weights = (
                        (path / "adapter_model.safetensors").is_file()
                        or (path / "adapter_model.bin").is_file()
                    )
                    if (path / "adapter_config.json").is_file() and has_weights:
                        found[name] = str(path.resolve())
                        break
                if found[name]:
                    break
            if found[name]:
                break
    return found
