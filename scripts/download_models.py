"""Download the open models the studio uses into models/ (or STUDIO_MODELS_DIR). Safe to re-run: files that are
already there with the right size are skipped.

    python scripts/download_models.py            # core: SDXL + VAE fix + pixel-art-xl LoRA + embeddings (~7.1 GB)
    python scripts/download_models.py --llm      # also Qwen3-4B-Instruct for the bundled TensorRT-LLM server (+7.6 GB)
    python scripts/download_models.py --list     # show what would be downloaded

All repositories are public (no Hugging Face token needed). Licences: see MODELS.md."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.settings import MODELS_DIR  # noqa: E402

TOKENIZER = ["merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]
GROUPS = {
    "core": [
        ("stabilityai/stable-diffusion-xl-base-1.0", "sdxl-base-1.0", 6.5,
         ["LICENSE.md", "model_index.json", "scheduler/scheduler_config.json",
          "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
          "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
          "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
          "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"]
         + [f"tokenizer/{f}" for f in TOKENIZER] + [f"tokenizer_2/{f}" for f in TOKENIZER]),
        ("madebyollin/sdxl-vae-fp16-fix", "sdxl-vae-fp16-fix", 0.3,
         ["config.json", "diffusion_pytorch_model.safetensors", "README.md"]),
        ("nerijs/pixel-art-xl", "lora/pixel-art-xl", 0.2, ["pixel-art-xl.safetensors", "README.md"]),
        ("BAAI/bge-small-en-v1.5", "embed/bge-small-en-v1.5", 0.13,
         ["1_Pooling/config.json", "config.json", "config_sentence_transformers.json", "model.safetensors",
          "modules.json", "README.md", "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
          "tokenizer_config.json", "vocab.txt"]),
    ],
    "llm": [
        ("Qwen/Qwen3-4B-Instruct-2507", "llm/Qwen3-4B-Instruct-2507", 7.6,
         ["config.json", "generation_config.json", "LICENSE", "merges.txt", "model.safetensors.index.json",
          "model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
          "model-00003-of-00003.safetensors", "README.md", "tokenizer.json", "tokenizer_config.json", "vocab.json"]),
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", action="store_true", help="also download the LLM (for the TensorRT-LLM server)")
    ap.add_argument("--list", action="store_true", help="only list the repositories and sizes")
    a = ap.parse_args()
    groups = ["core"] + (["llm"] if a.llm else [])
    repos = [r for g in groups for r in GROUPS[g]]
    print(f"Models folder: {MODELS_DIR}")
    for repo, sub, gb, files in repos:
        print(f"  {repo:45s} -> {sub:28s} ~{gb:.1f} GB, {len(files)} files")
    print(f"  total ~{sum(r[2] for r in repos):.1f} GB")
    if a.list:
        return
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    for repo, sub, _, files in repos:
        dst = MODELS_DIR / sub
        sizes = {p.path: p.size for p in api.get_paths_info(repo, files)}
        for f in files:
            p = dst / f
            if p.exists() and sizes.get(f) in (None, p.stat().st_size):
                continue
            print(f"  downloading {repo}/{f} ({(sizes.get(f) or 0) / 2**20:.0f} MB)", flush=True)
            hf_hub_download(repo, f, local_dir=dst)
        print(f"ok  {repo}")
    print("All models present.")


if __name__ == "__main__":
    main()
