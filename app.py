import os
import tempfile
from pathlib import Path

import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# Helper: transcribe audio via OpenAI Whisper
# ---------------------------------------------------------------------------
def transcribe_audio(audio_path: str) -> str:
    """Transcribe an audio file using OpenAI Whisper API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Set it in this Space's secrets to enable transcription.")
    client = OpenAI(api_key=api_key)
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="text"
        )
    return transcript


# ---------------------------------------------------------------------------
# Helper: call GPT to generate study guide
# ---------------------------------------------------------------------------
def generate_study_guide_from_transcript(transcript: str, system_prompt: str, temperature: float) -> str:
    """Given a transcript, use GPT-4o-mini to produce a structured study guide."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "Error: OPENAI_API_KEY not set. Set it in this Space's secrets to enable inference."

    client = OpenAI(api_key=api_key)
    user_message = f"""Here is a lecture transcript:

{transcript}

Please create a structured study guide with the following sections:
- **Key Concepts** (bullet list)
- **Practice Questions** (3–5 questions with brief answers)
- **Glossary** (important terms and definitions)
Use clear markdown formatting."""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=temperature,
            max_tokens=2000
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error during LLM call: {e}"


# ---------------------------------------------------------------------------
# Main generation function (wired to Gradio)
# ---------------------------------------------------------------------------
def generate_guide(audio_file, transcript_text, system_prompt, temperature):
    # 1. Obtain transcript
    if audio_file is not None:
        try:
            transcript = transcribe_audio(audio_file)
        except RuntimeError as e:
            return str(e)
        except Exception as e:
            return f"Transcription failed: {e}"
    elif transcript_text and transcript_text.strip():
        transcript = transcript_text.strip()
    else:
        return "Please provide either an audio recording or paste a transcript."

    # 2. Generate study guide
    return generate_study_guide_from_transcript(transcript, system_prompt, temperature)


# ---------------------------------------------------------------------------
# Example transcripts (hardcoded)
# ---------------------------------------------------------------------------
EXAMPLE_1 = """Today we're going to talk about photosynthesis. Plants use sunlight, water, and carbon dioxide to produce glucose and oxygen. The process happens in the chloroplasts, specifically in the thylakoid membranes. There are two stages: the light-dependent reactions and the Calvin cycle. In the light reactions, chlorophyll absorbs light energy and converts it into ATP and NADPH. Water is split, releasing oxygen. Then the Calvin cycle uses ATP and NADPH to fix carbon dioxide into glucose. Key enzymes include RuBisCO. Factors affecting rate: light intensity, CO2 concentration, temperature."""

EXAMPLE_2 = """Let's review the fundamentals of machine learning. Supervised learning uses labeled data to train a model to predict outputs. Common algorithms: linear regression, decision trees, SVMs, neural networks. Unsupervised learning finds patterns in unlabeled data – clustering (K-means) and dimensionality reduction (PCA). Overfitting happens when the model learns noise instead of signal; regularization helps. The bias-variance tradeoff is central: high bias underfits, high variance overfits. Evaluation metrics: accuracy, precision, recall, F1. Cross-validation is used to assess generalization."""


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Lecture Study Guide Generator", theme=gr.themes.Default()) as demo:
    gr.Markdown(
        """
        # 🎓 Lecture Study Guide Generator
        Upload an audio recording of a lecture (or paste a transcript) and get a structured study guide with key concepts, practice questions, and a glossary — all generated in seconds.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload audio recording",
                type="filepath",
                sources=["upload", "microphone"],
                waveform_options=gr.WaveformOptions(
                    waveform_color="#4A90D9"
                )
            )
        with gr.Column(scale=1):
            text_input = gr.Textbox(
                label="Or paste transcript",
                placeholder="Paste the full transcript here...",
                lines=8
            )

    with gr.Accordion("Advanced settings", open=False):
        system_prompt = gr.Textbox(
            label="System prompt",
            value="You are an expert tutor that creates clear, well-structured study guides from lecture transcripts. Use markdown formatting.",
            lines=2
        )
        temperature = gr.Slider(
            minimum=0.0, maximum=1.0, value=0.3, step=0.05,
            label="Creativity (temperature)"
        )

    generate_btn = gr.Button("Generate Study Guide", variant="primary")
    output = gr.Markdown(label="Study Guide")

    # Wire the button
    generate_btn.click(
        fn=generate_guide,
        inputs=[audio_input, text_input, system_prompt, temperature],
        outputs=output
    )

    # Examples (text only – audio examples would require hosting files)
    gr.Examples(
        examples=[
            [None, EXAMPLE_1],
            [None, EXAMPLE_2]
        ],
        inputs=[audio_input, text_input],
        label="Try these example transcripts",
        examples_per_page=2
    )

    gr.Markdown(
        """
        ---
        **Note:** This app uses OpenAI Whisper for transcription and GPT-4o-mini for study guide generation.
        Set the `OPENAI_API_KEY` secret in your Space settings to enable inference.
        """
    )


if __name__ == "__main__":
    demo.launch()
# not sure why
# nudge
# tweak
# adjust
# good enough
