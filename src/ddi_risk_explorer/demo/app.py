"""Gradio demo for the DDI Risk Explorer.

Run with:
    python -m src.ddi_risk_explorer.demo.app
    # or
    python scripts/run_demo.py

The demo pre-populates example drug pairs from the DrugBank test set so users
can try it without knowing SMILES syntax.
"""

import logging

from ..logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)

DISCLAIMER = (
    "⚠️ **Research use only.** This system is an ML research demo and has not been "
    "clinically validated. It must not be used to guide medical, clinical, or "
    "pharmaceutical decisions."
)

EXAMPLES = [
    # (smiles_a, name_a, smiles_b, name_b)
    (
        "CC(=O)Oc1ccccc1C(=O)O",
        "Aspirin",
        "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "Ibuprofen",
    ),
    (
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "Caffeine",
        "CC(C)(C)NCC(O)c1ccc(O)c(O)c1",
        "Salbutamol",
    ),
    (
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
        "Testosterone",
        "OC(=O)c1ccccc1",
        "Benzoic acid",
    ),
]


def _format_results(result: dict) -> str:
    if "error" in result:
        return f"**Error:** {result['error']}"

    lines = []
    lines.append(f"### Predicted Interactions: {result['drug_a']} + {result['drug_b']}\n")
    for pred in result["top_predictions"]:
        bar = "█" * int(pred["probability"] * 20)
        lines.append(
            f"**Rank {pred['rank']}** — `{pred['probability']:.1%}` confidence  \n"
            f"{pred['interaction_text']}  \n"
            f"`[{bar:<20}]`\n"
        )
    lines.append(f"\n---\n{result['disclaimer']}")
    return "\n".join(lines)


_PREDICTOR = None
_PREDICTOR_ERROR: str | None = None


def _get_predictor():
    """Lazy-load the predictor once and cache it for subsequent calls."""
    global _PREDICTOR, _PREDICTOR_ERROR
    if _PREDICTOR is not None or _PREDICTOR_ERROR is not None:
        return _PREDICTOR, _PREDICTOR_ERROR
    try:
        from ..inference.predictor import DDIPredictor, ModelNotLoadedError
        _PREDICTOR = DDIPredictor.from_checkpoint()
    except ImportError as e:
        _PREDICTOR_ERROR = f"**Dependency error:** {e}"
    except ModelNotLoadedError:
        _PREDICTOR_ERROR = (
            "**Model not loaded.** No trained checkpoint found.  \n"
            "Run `python scripts/train_model.py` to train the model first.  \n"
            "For a quick test: `python scripts/train_model.py --quick`"
        )
    except Exception as e:  # noqa: BLE001
        _PREDICTOR_ERROR = f"**Model load error:** {e}"
    return _PREDICTOR, _PREDICTOR_ERROR


def run_prediction(smiles_a: str, name_a: str, smiles_b: str, name_b: str, top_k: int):
    smiles_a, smiles_b = smiles_a.strip(), smiles_b.strip()
    name_a = name_a.strip() or "Drug A"
    name_b = name_b.strip() or "Drug B"

    if not smiles_a:
        return "Please enter a SMILES string for Drug A."
    if not smiles_b:
        return "Please enter a SMILES string for Drug B."

    predictor, err = _get_predictor()
    if err is not None:
        return err

    result = predictor.predict(smiles_a, smiles_b, name_a, name_b, top_k=top_k)
    return _format_results(result)


def build_demo():
    import gradio as gr

    with gr.Blocks(
        title="Drug Interaction Risk Explorer",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
# Drug Interaction Risk Explorer
**GNN-based drug-drug interaction prediction** · Research demo · DrugBank DDI dataset

""" + DISCLAIMER
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Drug A")
                smiles_a = gr.Textbox(label="SMILES", placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O", lines=2)
                name_a = gr.Textbox(label="Drug name (optional)", placeholder="e.g. Aspirin")

            with gr.Column():
                gr.Markdown("### Drug B")
                smiles_b = gr.Textbox(label="SMILES", placeholder="e.g. CC(C)Cc1ccc(cc1)...", lines=2)
                name_b = gr.Textbox(label="Drug name (optional)", placeholder="e.g. Ibuprofen")

        with gr.Row():
            top_k = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Top K predictions")
            predict_btn = gr.Button("Predict Interaction", variant="primary")

        output = gr.Markdown(label="Prediction")

        gr.Markdown("### Example drug pairs")
        gr.Examples(
            examples=[[s_a, n_a, s_b, n_b, 3] for s_a, n_a, s_b, n_b in EXAMPLES],
            inputs=[smiles_a, name_a, smiles_b, name_b, top_k],
            outputs=output,
            fn=run_prediction,
            cache_examples=False,
        )

        predict_btn.click(
            fn=run_prediction,
            inputs=[smiles_a, name_a, smiles_b, name_b, top_k],
            outputs=output,
        )

        gr.Markdown(
            """
---
**Data:** DrugBank DDI via [Therapeutics Data Commons](https://tdcommons.ai/) · 191,808 drug pairs · 86 interaction types
**Model:** Edge-aware GINEConv (4 layers, shared encoder, weight-tied) + bilinear co-attention head
**Limitations:** Dependent on DrugBank data quality · 86-class imbalanced task · No clinical validation · 32-point warm-to-cold-drug accuracy gap
**Source:** [GitHub Repository](https://github.com/kareemindata/ddi-risk-explorer)
"""
        )

    return demo


def main():
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()
