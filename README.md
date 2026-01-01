# Qwen Image 2512 GUI

A Gradio-based GUI for the Qwen-Image-2512 text-to-image model, optimized for Apple Silicon (MPS).

## Features

- Text-to-image generation with detailed prompts
- Multiple aspect ratio presets (1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3)
- Adjustable inference steps and CFG scale
- Seed control for reproducible results
- Progress tracking during generation
- Optimized for Apple Silicon (MPS) with bfloat16 support

## Requirements

- Python 3.10+
- macOS with Apple Silicon (M1/M2/M3/M4) or NVIDIA GPU
- ~20GB disk space for model download
- 16GB+ RAM recommended (32GB+ for best performance)
- PyTorch 2.3+ recommended for bfloat16 support on MPS

## Installation

```bash
# Create virtual environment
python3 -m venv venv

# Install dependencies
./venv/bin/pip install -r requirements.txt
```

## Usage

```bash
# Run the app
./venv/bin/python app.py

# Or use the start script
./start.sh
```

Then open http://localhost:7860 in your browser.

## How to Use

1. Click "Load Model" (first run downloads ~20GB model)
2. Enter your text prompt describing the image
3. Optionally add a negative prompt
4. Select aspect ratio and adjust settings
5. Click "Generate Image"

### Example Prompts

- "A photorealistic portrait of a young woman with natural lighting"
- "A serene mountain landscape at sunset with a lake reflection"
- "A golden retriever in a sunny park, ultra detailed fur"
- "A futuristic cyberpunk city at night with neon lights"

### Settings

- **Inference Steps**: Higher = better quality but slower (default: 50)
- **CFG Scale**: Controls prompt adherence (default: 4.0)
- **Seed**: Set a specific seed for reproducible results (-1 for random)

## Technical Notes

- **Apple Silicon (MPS)**: Uses bfloat16 for optimal performance (PyTorch 2.3+)
- **NVIDIA GPU**: Uses bfloat16 for fast inference
- **CPU/Older PyTorch**: Falls back to float32

## License

Apache 2.0 (same as Qwen-Image-2512 model)
