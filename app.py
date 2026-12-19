"""Gradio demo (BONUS 5.1) connected to the real trained checkpoints + documentation RAG chatbot (BONUS 5.2).
Run:  python app/app.py [--share]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gradio as gr
from src.config import CFG
from src.inference import ScratchChat, HFChat
from src.utils import get_device
from rag.rag_chatbot import DocRAG

NAMES = {"gru": "Model 1 - GRU seq2seq + attention", "transformer": "Model 2 - Transformer (from scratch)", "mt5": "Model 3 - mT5-small (fine-tuned)"}
_cache, device = {}, get_device()


def get_model(key):
    if key not in _cache:
        a = CFG.art_dir
        if key == "mt5":
            p = a / "mt5" / "best"
            if not p.exists(): raise gr.Error("Checkpoint missing: run notebook 03 first.")
            _cache[key] = HFChat.from_pretrained(p, device, CFG)
        else:
            p = a / key / "best.pt"
            if not p.exists(): raise gr.Error(f"Checkpoint missing: run the training notebook for '{key}' first.")
            _cache[key] = ScratchChat.from_checkpoint(p, a / "sp_joint.model", device, CFG)
    return _cache[key]


def respond(message, history, model_name, strategy, temperature):
    context = message  # single-turn context = the setting the models were trained on
    kw = {"temperature": temperature} if strategy == "sample" else {}
    keys = list(NAMES) if model_name == "Compare all models" else [k for k, v in NAMES.items() if v == model_name]
    outs = [(k, get_model(k).reply([context], strategy, **kw)[0]) for k in keys]
    if len(outs) == 1:
        return outs[0][1] or "(empty reply)"
    return "\n\n".join(f"**{NAMES[k]}**\n{r or '(empty reply)'}" for k, r in outs)


rag = DocRAG()


def help_answer(q):
    ans, hits = rag.answer(q)
    return ans, "\n\n".join(f"[{s:.2f}] {t}" for t, _, s in hits)


def build():
    with gr.Blocks(title="Multilingual Dialogue Assistant") as demo:
        gr.Markdown("# Multilingual Dialogue Assistant (English / العربية)")
        with gr.Tab("Chat"):
            model = gr.Dropdown(["Compare all models"] + list(NAMES.values()), value="Compare all models", label="Model")
            strat = gr.Radio(["greedy", "beam", "sample"], value="beam", label="Decoding")
            temp = gr.Slider(0.3, 1.5, 0.8, step=0.1, label="Temperature (sampling only)")
            gr.ChatInterface(respond, type="messages", additional_inputs=[model, strat, temp],
                             examples=[["What do you usually do on weekends?"], ["ماذا تفعل عادة في عطلة نهاية الأسبوع؟"]])
        with gr.Tab("Help (documentation RAG)"):
            q = gr.Textbox(label="Ask about the application")
            a = gr.Textbox(label="Answer (grounded in the documentation)", lines=6)
            r = gr.Textbox(label="Retrieved sections [similarity]", lines=4)
            gr.Button("Ask").click(help_answer, q, [a, r])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--share", action="store_true"); args = ap.parse_args()
    build().launch(share=args.share)
