SFT_ABLATION = [
    {"model": "Model_SFT-Rand1k", "n_train": 1000, "steps": 189, "final_val_loss": 2.0868493374, "peak_vram_gb": 6.036, "seconds": 6649.53},
    {"model": "Model_SFT-IFD1k", "n_train": 1000, "steps": 189, "final_val_loss": 2.0475581496, "peak_vram_gb": 6.036, "seconds": 6881.10},
    {"model": "Model_SFT-GP-Top1k", "n_train": 1000, "steps": 189, "final_val_loss": 2.0997239873, "peak_vram_gb": 5.585, "seconds": 4849.43},
    {"model": "Model_SFT-GP-Strat1k", "n_train": 1000, "steps": 189, "final_val_loss": 2.0911552943, "peak_vram_gb": 6.028, "seconds": 4284.23},
]

ALIGNMENT_RUNS = [
    {"model": "Model_GP-DPO", "method": "DPO", "beta": 0.1, "alpha": 0.0, "accuracy": 0.653125, "margin": 0.1440866933, "peak_vram_gb": 5.634, "minutes": 171.974},
    {"model": "Model_GP-GRPO", "method": "GRPO", "beta": 0.04, "initial_reward": -5.2563720703, "final_reward": -6.0157211304, "peak_vram_gb": 6.943, "minutes": 90.241},
    {"model": "Model_GP-RDPO", "method": "R-DPO", "beta": 0.1, "alpha": 0.05, "accuracy": 0.5625, "margin": 0.1162492155, "peak_vram_gb": 5.634, "minutes": 170.735},
    {"model": "Model_IFD-DPO", "method": "DPO", "beta": 0.1, "alpha": 0.0, "accuracy": 0.65, "margin": 0.1343480766, "peak_vram_gb": 5.634, "minutes": 174.442},
    {"model": "Model_IFD-GRPO", "method": "GRPO", "beta": 0.04, "initial_reward": -7.2503875732, "final_reward": -7.2471231461, "peak_vram_gb": 6.942, "minutes": 101.197},
    {"model": "Model_IFD-RDPO", "method": "R-DPO", "beta": 0.1, "alpha": 0.05, "accuracy": 0.609375, "margin": 0.1146553508, "peak_vram_gb": 5.634, "minutes": 168.110},
]

GENERATIONS = [
    {"model": "Model_SFT-GP-Strat1k", "set": "no_robots", "finished_frac": 0.872, "tokens_mean": 160.136, "peak_vram_gb": 3.279},
    {"model": "Model_SFT-GP-Top1k", "set": "no_robots", "finished_frac": 0.904, "tokens_mean": 151.644, "peak_vram_gb": 3.390},
    {"model": "Model_SFT-Rand1k", "set": "no_robots", "finished_frac": 0.932, "tokens_mean": 194.412, "peak_vram_gb": 3.502},
    {"model": "Model_SFT-IFD1k", "set": "no_robots", "finished_frac": 0.776, "tokens_mean": 256.456, "peak_vram_gb": 3.167},
    {"model": "Model_GP-GRPO", "set": "no_robots", "finished_frac": 0.884, "tokens_mean": 165.884, "peak_vram_gb": 3.725, "kl_mean": 0.0025171498},
    {"model": "Model_GP-DPO", "set": "no_robots", "finished_frac": 0.908, "tokens_mean": 161.888, "peak_vram_gb": 3.836, "kl_mean": 0.0013986341},
    {"model": "Model_GP-RDPO", "set": "no_robots", "finished_frac": 0.844, "tokens_mean": 192.200, "peak_vram_gb": 3.948, "kl_mean": 0.0045063669},
]

JUDGE_RESULTS = [
    {"model_a": "Model_SFT-GP-Strat1k", "model_b": "Model_SFT-Rand1k", "win_rate": 28.6, "lc_win_rate": 28.753774553, "mean_len_a": 160.136, "mean_len_b": 194.412},
    {"model_a": "Model_SFT-GP-Strat1k", "model_b": "Model_SFT-IFD1k", "win_rate": 51.2, "lc_win_rate": 47.0761588876, "mean_len_a": 160.136, "mean_len_b": 256.456},
    {"model_a": "Model_SFT-GP-Strat1k", "model_b": "Model_SFT-GP-Top1k", "win_rate": 44.6, "lc_win_rate": 44.8121873709, "mean_len_a": 160.136, "mean_len_b": 151.644},
    {"model_a": "Model_GP-GRPO", "model_b": "Model_IFD-GRPO", "win_rate": 48.2, "lc_win_rate": 42.63834075, "mean_len_a": 165.884, "mean_len_b": 267.248},
    {"model_a": "Model_GP-DPO", "model_b": "Model_IFD-DPO", "win_rate": 50.0, "lc_win_rate": 43.1859797862, "mean_len_a": 161.888, "mean_len_b": 283.840},
    {"model_a": "Model_GP-RDPO", "model_b": "Model_IFD-RDPO", "win_rate": 42.4, "lc_win_rate": 37.9942026084, "mean_len_a": 192.200, "mean_len_b": 297.224},
]


def benchmark_payload():
    return {
        "seed": 42,
        "judge_precomputed": 4600,
        "judge_source": "Prometheus-2-7B ön-hesaplı sonuç önbelleği",
        "gpu_budget_gb": 8,
        "live_vram_gb": 3.948,
        "training_vram_gb": 6.943,
        "sft_ablation": SFT_ABLATION,
        "alignment_runs": ALIGNMENT_RUNS,
        "generations": GENERATIONS,
        "judge_results": JUDGE_RESULTS,
    }
