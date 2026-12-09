
import os
import torch
import gradio as gr

from datetime import datetime
from secrets import randbelow
from functools import lru_cache
from diffusers import StableDiffusionPipeline


# --------------------------------
# 1. Application Configuration
# --------------------------------

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------
# 2. Hardware Detection
# --------------------------------

if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE = torch.float16

elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
    DTYPE = torch.float16

else:
    DEVICE = "cpu"
    DTYPE = torch.float32


print("Selected Device:", DEVICE)


# --------------------------------
# 3. Lazy Model Loading
# --------------------------------

@lru_cache(maxsize=1)
def load_model():

    print("Loading Stable Diffusion model...")

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        use_safetensors=True
    )

    pipe = pipe.to(DEVICE)

    pipe.enable_attention_slicing()

    print("Model loaded successfully!")

    return pipe


# --------------------------------
# 4. Image Generation Function
# --------------------------------

def generate_image(
    prompt,
    negative_prompt,
    steps,
    guidance,
    width,
    height,
    seed,
    progress=gr.Progress()
):

    if not prompt or not prompt.strip():
        raise gr.Error("Please enter an image description.")

    # Random or fixed seed
    if seed < 0:
        seed = randbelow(2147483647)

    # Load model
    pipe = load_model()

    # Reproducible random generator
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    # Track generation progress
    def callback(pipe, step, timestep, callback_kwargs):

        progress(
            (step + 1) / steps,
            desc=f"Generating image: Step {step + 1}/{steps}"
        )

        return callback_kwargs

    # Generate image
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        width=int(width),
        height=int(height),
        generator=generator,
        callback_on_step_end=callback,
        callback_on_step_end_tensor_inputs=["latents"]
    ).images[0]

    # Save generated image
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"generated_{timestamp}_seed_{seed}.png"

    filepath = os.path.join(OUTPUT_DIR, filename)

    image.save(filepath)

    print("Image saved:", filepath)

    return image, filepath


# --------------------------------
# 5. Gradio User Interface
# --------------------------------

with gr.Blocks(title="Stable Diffusion Image Generator") as demo:

    gr.Markdown(
        """
        # Stable Diffusion Image Generator

        ### Generate AI images using your imagination!

        Enter a description and let Stable Diffusion
        transform your text into an image.
        """
    )

    gr.Markdown(f"**Execution Device:** {DEVICE.upper()}")

    with gr.Row():

        with gr.Column():

            prompt = gr.Textbox(
                label="Enter Your Prompt",
                placeholder="A horse running on ocean waves at sunset...",
                lines=3
            )

            negative_prompt = gr.Textbox(
                label="Negative Prompt",
                placeholder="blurry, low quality, distorted"
            )

            with gr.Accordion("Generation Settings", open=True):

                steps = gr.Slider(
                    1, 50, value=25,
                    step=1,
                    label="Inference Steps"
                )

                guidance = gr.Slider(
                    1.0, 15.0, value=7.5,
                    step=0.5,
                    label="Guidance Scale"
                )

                width = gr.Slider(
                    256, 768, value=512,
                    step=64,
                    label="Image Width"
                )

                height = gr.Slider(
                    256, 768, value=512,
                    step=64,
                    label="Image Height"
                )

                seed = gr.Number(
                    value=-1,
                    precision=0,
                    label="Seed (-1 for random)"
                )

            generate_btn = gr.Button(
                "Generate Image",
                variant="primary"
            )

        with gr.Column():

            output_image = gr.Image(
                label="Generated Image",
                type="pil"
            )

            download_file = gr.File(
                label="Download Generated Image"
            )

    gr.Examples(
        examples=[
            ["A beautiful sunset over mountains"],
            ["A futuristic city with flying cars"],
            ["A cute golden retriever in a garden"],
            ["A horse running on ocean waves"]
        ],
        inputs=[prompt]
    )

    generate_btn.click(
        fn=generate_image,
        inputs=[
            prompt,
            negative_prompt,
            steps,
            guidance,
            width,
            height,
            seed
        ],
        outputs=[
            output_image,
            download_file
        ]
    )


# --------------------------------
# 6. Start Application
# --------------------------------

if __name__ == "__main__":

    demo.launch()
