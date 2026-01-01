import torch
import gradio as gr
from diffusers import DiffusionPipeline

# Global pipeline variable
pipeline = None
current_device = None
current_dtype = None

# Aspect ratio presets
ASPECT_RATIOS = {
    "1:1 (Square)": (1328, 1328),
    "16:9 (Landscape)": (1664, 928),
    "9:16 (Portrait)": (928, 1664),
    "4:3 (Standard)": (1472, 1104),
    "3:4 (Portrait)": (1104, 1472),
    "3:2 (Photo)": (1584, 1056),
    "2:3 (Photo Portrait)": (1056, 1584),
}


def get_device_and_dtype():
    """Determine the best device and dtype for the current hardware."""
    if torch.backends.mps.is_available():
        device = "mps"
        # Check PyTorch version for bfloat16 support on MPS
        # PyTorch 2.3+ has better bfloat16 support on MPS
        pytorch_version = tuple(int(x) for x in torch.__version__.split(".")[:2])
        if pytorch_version >= (2, 3):
            # Try bfloat16 first - more stable than float16 on MPS
            dtype = torch.bfloat16
        else:
            # Fallback to float32 for older PyTorch on MPS
            dtype = torch.float32
    elif torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32

    return device, dtype


def load_model(progress=gr.Progress()):
    """Load the Qwen Image model onto device."""
    global pipeline, current_device, current_dtype

    if pipeline is not None:
        return f"Model already loaded on {current_device}!"

    progress(0, desc="Detecting hardware...")

    current_device, current_dtype = get_device_and_dtype()

    progress(0.1, desc=f"Using device: {current_device} with {current_dtype}")
    progress(0.2, desc="Loading model from Hugging Face (this may take a while)...")

    try:
        # Load the pipeline with the determined dtype
        pipeline = DiffusionPipeline.from_pretrained(
            "Qwen/Qwen-Image-2512",
            torch_dtype=current_dtype,
            use_safetensors=True,
        )

        progress(0.7, desc="Moving model to device...")
        pipeline = pipeline.to(current_device)

        # Enable memory optimizations
        if hasattr(pipeline, "enable_attention_slicing"):
            pipeline.enable_attention_slicing()

        progress(1.0, desc="Model loaded successfully!")
        return f"Model loaded on {current_device} with {current_dtype}"

    except Exception as e:
        # If bfloat16 fails on MPS, fallback to float32
        if current_device == "mps" and current_dtype == torch.bfloat16:
            progress(0.3, desc="bfloat16 failed, falling back to float32...")
            current_dtype = torch.float32

            pipeline = DiffusionPipeline.from_pretrained(
                "Qwen/Qwen-Image-2512",
                torch_dtype=current_dtype,
                use_safetensors=True,
            )

            progress(0.7, desc="Moving model to device...")
            pipeline = pipeline.to(current_device)

            if hasattr(pipeline, "enable_attention_slicing"):
                pipeline.enable_attention_slicing()

            progress(1.0, desc="Model loaded successfully!")
            return f"Model loaded on {current_device} with {current_dtype} (fallback)"
        else:
            raise e


def generate_image(
    prompt,
    negative_prompt,
    aspect_ratio,
    num_inference_steps,
    true_cfg_scale,
    seed,
    progress=gr.Progress(),
):
    """Generate an image from a text prompt."""
    global pipeline, current_device

    if pipeline is None:
        return None, "Please load the model first!"

    if not prompt or prompt.strip() == "":
        return None, "Please enter a prompt!"

    progress(0.1, desc="Starting generation...")

    # Get dimensions from aspect ratio
    width, height = ASPECT_RATIOS.get(aspect_ratio, (1328, 1328))

    # Set up generator for reproducibility
    if seed == -1:
        generator = None
        seed_used = "random"
    else:
        # Use CPU generator for MPS compatibility
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        seed_used = int(seed)

    progress(0.2, desc=f"Generating {width}x{height} image...")

    # Use default negative prompt if none provided (from official demo)
    if not negative_prompt or not negative_prompt.strip():
        negative_prompt = "低分辨率，低画质，肢体畸形，手指畸形，画面过饱和，蜡像感，人脸无细节，过度光滑，画面具有AI感。构图混乱。文字模糊，扭曲。"

    try:
        # Run inference with no_grad for memory efficiency
        with torch.no_grad():
            # Use guidance_scale=1.0 with true_cfg_scale for actual guidance
            # This matches the official Qwen demo implementation
            output = pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=int(num_inference_steps),
                guidance_scale=1.0,  # Fixed at 1.0 per official implementation
                true_cfg_scale=float(true_cfg_scale),
                generator=generator,
            )

        # Sync MPS to ensure computation is complete
        if current_device == "mps":
            torch.mps.synchronize()

        progress(1.0, desc="Done!")
        output_image = output.images[0]

        return (
            output_image,
            f"Generation complete! Size: {width}x{height}, Seed: {seed_used}",
        )

    except Exception as e:
        return None, f"Error during generation: {str(e)}"


# Create the Gradio interface
with gr.Blocks(title="Qwen Image 2512") as demo:
    gr.Markdown("# Qwen Image 2512")
    gr.Markdown(
        "Generate images from text prompts using the Qwen-Image-2512 model. Optimized for Apple Silicon (MPS)."
    )

    with gr.Row():
        load_btn = gr.Button("Load Model", variant="primary", scale=1)
        model_status = gr.Textbox(label="Model Status", interactive=False, scale=2)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Prompt")
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="Describe the image you want to generate...",
                lines=4,
            )
            negative_prompt_input = gr.Textbox(
                label="Negative Prompt (Optional)",
                placeholder="What to avoid in the image (leave empty for default)...",
                lines=2,
            )

            with gr.Accordion("Settings", open=True):
                aspect_ratio = gr.Dropdown(
                    choices=list(ASPECT_RATIOS.keys()),
                    value="16:9 (Landscape)",
                    label="Aspect Ratio",
                )
                num_inference_steps = gr.Slider(
                    minimum=10,
                    maximum=100,
                    value=50,
                    step=5,
                    label="Inference Steps",
                )
                true_cfg_scale = gr.Slider(
                    minimum=1.0,
                    maximum=10.0,
                    value=4.0,
                    step=0.5,
                    label="CFG Scale",
                )
                seed = gr.Number(value=-1, label="Seed (-1 for random)")

            generate_btn = gr.Button("Generate Image", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("### Output")
            output_image = gr.Image(label="Generated Image", type="pil")
            output_status = gr.Textbox(label="Status", interactive=False)

    # Wire up events
    load_btn.click(fn=load_model, outputs=model_status)
    generate_btn.click(
        fn=generate_image,
        inputs=[
            prompt_input,
            negative_prompt_input,
            aspect_ratio,
            num_inference_steps,
            true_cfg_scale,
            seed,
        ],
        outputs=[output_image, output_status],
    )

    gr.Markdown("""
    ## Tips
    - Click "Load Model" first (downloads ~20GB on first run)
    - Write detailed prompts for better results
    - Use negative prompts to avoid unwanted elements
    - Higher inference steps = better quality but slower
    - Set a seed for reproducible results
    
    ## Example Prompts
    - "A photorealistic portrait of a young woman with natural lighting"
    - "A serene mountain landscape at sunset with a lake reflection"
    - "A golden retriever in a sunny park, ultra detailed fur"
    
    ## Notes
    - On Apple Silicon: Uses bfloat16 (PyTorch 2.3+) or float32 (fallback)
    - On NVIDIA GPU: Uses bfloat16 for optimal performance
    """)


if __name__ == "__main__":
    demo.launch()
