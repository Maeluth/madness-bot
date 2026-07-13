# Madness Bot

AI-powered image generator that applies "madness" effects to images using Stable Diffusion inpainting, SAM (Segment Anything Model) segmentation, and CLIP critic.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

## How it works

1. **SAM** segments the input image into regions
2. **Stable Diffusion** inpaints selected regions with surreal/madness transformations
3. **CLIP** critic evaluates the result against a "madness" prompt
4. The process iterates to maximize the madness score

## Features

- Gradio web UI with real-time preview
- CLI mode for batch processing
- Multiple strategies (chaos, corruption, glitch, void)
- Seed-based reproducibility

## Requirements

- Python 3.10+
- CUDA-capable GPU with 8GB+ VRAM
- HuggingFace API token for model access
