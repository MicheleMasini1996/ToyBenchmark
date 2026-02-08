#!/usr/bin/env python3
"""
Download GGUF models for benchmarking.
Downloads Qwen 2.5 Coder 7B Instruct and Llama 3.1 8B Instruct in q4_k_m and q8_0 quantizations.
"""

from pathlib import Path
from huggingface_hub import hf_hub_download
from tqdm import tqdm

# Models configuration
MODELS = {
    "Qwen2.5-Coder-7B-Instruct": {
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "files": {
            "q4_k_m": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
            "q8_0": "qwen2.5-coder-7b-instruct-q8_0.gguf",
        }
    },
    "Llama-3.1-Storm-8B": {
        "repo_id": "bartowski/Llama-3.1-Storm-8B-GGUF",
        "files": {
            "q4_k_m": "Llama-3.1-Storm-8B-Q4_K_M.gguf",
            "q8_0": "Llama-3.1-Storm-8B-Q8_0.gguf",
        }
    },
    "Llama-3.1-8B-Instruct": {
        "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "files": {
            "q4_k_m": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "q8_0": "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf",
        }
    }
}

def download_models(models_dir: Path = Path("./models")):
    """Download all GGUF models to the specified directory."""
    models_dir.mkdir(parents=True, exist_ok=True)
    
    downloaded_files = []
    
    for model_name, config in tqdm(MODELS.items(), desc="Models"):
        repo_id = config["repo_id"]
        
        for quant, filename in tqdm(config["files"].items(), desc=f"  {model_name}", leave=False):
            # Create a consistent local filename
            local_name = f"{model_name}-{quant}.gguf"
            local_path = models_dir / local_name
            
            if local_path.exists():
                print(f"✓ Already exists: {local_name}")
                downloaded_files.append(local_path)
                continue
            
            print(f"⬇ Downloading: {repo_id}/{filename}")
            
            try:
                # Download to cache and get the path
                cached_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=models_dir,
                    local_dir_use_symlinks=False,
                )
                
                # Rename to consistent naming scheme
                cached_file = Path(cached_path)
                if cached_file.exists() and cached_file.name != local_name:
                    cached_file.rename(local_path)
                    print(f"✓ Saved as: {local_name}")
                else:
                    print(f"✓ Downloaded: {local_name}")
                
                downloaded_files.append(local_path)
                
            except Exception as e:
                print(f"✗ Failed to download {filename}: {e}")
    
    print("\n" + "="*50)
    print("Download Summary:")
    print("="*50)
    for f in downloaded_files:
        size_gb = f.stat().st_size / (1024**3) if f.exists() else 0
        print(f"  {f.name}: {size_gb:.2f} GB")
    
    return downloaded_files


def get_model_path(model_name: str, quant: str, models_dir: Path = Path("./models")) -> Path:
    """Get the path to a specific model file."""
    local_name = f"{model_name}-{quant}.gguf"
    return models_dir / local_name


if __name__ == "__main__":
    print("="*50)
    print("LLM Benchmark - Model Downloader")
    print("="*50)
    print()
    download_models()
