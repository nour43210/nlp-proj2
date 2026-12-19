# Multilingual Neural Dialogue Generation (English / Arabic): GRU Seq2Seq vs. Transformer from Scratch vs. Fine-tuned mT5

**Course:** NLP – Final Project, Option 2 · **Team:** [TEAM: names and IDs of all members]

> Numbers in this report are inserted automatically from `results/*.json` by `report/make_report.py`; text marked `[TEAM: …]` must be written by the team after reading its own results.

---
## 1. Introduction
**Task.** Given a user message (and, where available, the previous turn), generate a relevant, fluent and coherent reply **in the same language as the input**. We cover two languages: English and Arabic.

**Why it is hard.** Dialogue is a one-to-many problem (many valid replies), models tend to produce generic replies, and Arabic is morphologically rich with a different script, which affects tokenisation and language consistency of the replies.

**What we did.** We built one multilingual system three ways and compared them under identical data, splits and metrics: (1) a bidirectional-GRU seq2seq with attention, (2) an encoder-decoder Transformer implemented from scratch in PyTorch, (3) the pretrained multilingual mT5-small fine-tuned on the same data. [TEAM: one paragraph on your main findings, written after Section 7.]

## 2. Dataset Description
| Language | Dataset | Domain | Source |
|---|---|---|---|
| English | DailyDialog (Li et al., 2017) | everyday multi-turn conversations | `li2017dailydialog/daily_dialog` |
| Arabic | Arabic EmpatheticDialogues | emotional conversations (machine-translated) | `arbml/arabic_empathetic_conversations` |

Pairs are (context → response). At most 30 000 (default) pairs per language are used (see `src/config.py`); context = previous turn(s) joined with `<sep>`.

**Data quality (missing / duplicate / malformed):**

{{TABLE_DATASET}}

**Filtering applied:**

{{TABLE_FILTER}}

Visualisations (length distributions, frequent words, generic-reply concentration, script ratio) are in `figures/eda_overview.png` and `figures/eda_script_ratio.png`.

**Limitations and biases.** (i) the two datasets differ in domain and style, so language and domain are confounded; (ii) the Arabic data is machine-translated MSA with no dialects; (iii) Arabic is single-turn while English is multi-turn (we use only the previous turn for both); (iv) frequent short replies dominate and encourage generic output; (v) no toxicity filtering; (vi) reference-based metrics penalise valid alternative replies. [TEAM: add anything you observed in the data.]

## 3. Data Preprocessing
* Cleaning is deliberately light: NFKC normalisation, whitespace; English – repaired DailyDialog tokenisation artefacts (`don ’ t`→`don't`, ` .`→`.`); Arabic – removed tashkeel and tatweel only. **Punctuation and casing are kept** because they carry dialogue meaning (questions vs. statements).
* Filtering: empty, URL-containing, out-of-range length (response ≤ 50 words, context ≤ 120 words), wrong-script and duplicate pairs.
* **Leakage-aware split (80/10/10):** pairs of the same conversation (English) or block of 20 consecutive rows (Arabic) always stay in one split; exact (context, response) pairs shared between train and val/test are removed from train.
* A fixed, seeded test subset (`data/processed/eval_subset.csv`, 300 pairs per language) is used for the generation-based metrics so that all models are scored on the same inputs.

**Tokenisation.** Models 1–2 use a joint SentencePiece-BPE tokenizer (8 000 pieces, trained on the training split only, byte-fallback, specials `<pad> <unk> <s> </s> <sep>`). Model 3 uses mT5's own SentencePiece-unigram tokenizer (250 k vocabulary), which is mandatory because the pretrained embeddings are tied to it. A word-level vocabulary was also tested to motivate sub-words:

{{TABLE_TOKENIZATION}}

## 4. Model Architectures
### 4.1 Model 1 – GRU seq2seq with attention
Embedding (256) → 2-layer **bidirectional GRU encoder** (hidden 512, packed sequences) → final states concatenated and projected with `tanh` to initialise the decoder → **GRU decoder** whose input at each step is `[embedding(previous token); context vector]`, where the context vector comes from **Bahdanau additive attention** `e_i = vᵀ tanh(W_e h_i + W_d s_{t−1})` over the (padding-masked) encoder states → output layer on `[GRU output; context; embedding]`. Trained with teacher forcing. Code: `src/seq2seq_gru.py`. [TEAM: insert architecture diagram, e.g. exported from the notebook or drawn by hand.]

### 4.2 Model 2 – Transformer implemented from scratch
Components implemented by us (`src/transformer_scratch.py`): scaled dot-product attention (`softmax(QKᵀ/√d_k)V`), multi-head attention (4 heads, `d_k = 64`), sinusoidal positional encodings, position-wise feed-forward (1024), residual connections + LayerNorm (pre-LN; post-LN available and ablated), 3 encoder and 3 decoder layers, decoder masked self-attention + encoder–decoder cross-attention, padding and causal masks, tied embeddings. No `nn.Transformer*` or `nn.MultiheadAttention` is used; correctness is checked by unit tests (`tests/test_models.py`: equality with PyTorch's reference attention, padding invariance, causality, overfitting a tiny batch). [TEAM: insert diagram.]

### 4.3 Model 3 – Fine-tuned mT5-small
`google/mt5-small` (pretrained encoder-decoder, 101 languages) loaded with Hugging Face Transformers with its own tokenizer; input `context` (turns separated by `|`) → target `response`; all weights fine-tuned; no architectural modification. No language tag is given – the model must infer the language from the input.

**Decoding (all models).** Greedy, beam search (4 beams, length penalty 0.8) and top-k/top-p sampling (k=50, p=0.9, T=0.8), each with a no-repeat-3-gram constraint.

## 5. Model Training
Optimiser/schedule: Models 1–2 Adam (β₂ = 0.98) with gradient clipping 1.0, early stopping on validation loss, best checkpoint saved; Model 1 `ReduceLROnPlateau`, Model 2 warm-up + inverse-sqrt decay and label smoothing 0.1; Model 3 AdamW with linear warm-up/decay in fp32 (mT5 is unstable in fp16). Seed 42 everywhere.

**Final hyper-parameters:**

{{HPARAMS_FINAL}}

**Hyper-parameter search (short runs, validation loss):**

Model 1:

{{TABLE_HP_GRU}}

Model 2 (includes the pre-LN vs. post-LN ablation, `norm_first`):

{{TABLE_HP_TR}}

Model 3:

{{TABLE_HP_MT5}}

**Loss curves:** `figures/curves_gru.png`, `figures/curves_transformer.png`, `figures/curves_mt5.png`, `figures/val_loss_all.png`.
[TEAM: embed the three figures and describe over-/under-fitting, when early stopping triggered, and every training difficulty you met (e.g. exploding loss, slow convergence, mT5 fp16 NaNs, GPU memory).]

## 6. Model Evaluation
**Metrics.** *Relevance:* BLEU, chrF and ROUGE-L against the reference (all language-agnostic; ROUGE-L uses our own implementation because the common package discards Arabic letters). *Diversity:* distinct-1/2, unique-reply ratio, share of the ten most frequent replies. *Coherence/consistency:* repetition rate (repeated 3-grams), language-match rate (reply script = input script), average length. A blind human evaluation (relevance, fluency, coherence, 1–5) complements them. Perplexity is reported per model but is **not comparable** between Models 1–2 (BPE tokens) and Model 3 (mT5 tokens).

Test subset: 300 English + 300 Arabic pairs, identical for all models.

**Beam search, overall:**

{{TABLE_BEAM}}

**Greedy:**

{{TABLE_GREEDY}}

**Sampling:**

{{TABLE_SAMPLE}}

**English only (beam):**

{{TABLE_EN}}

**Arabic only (beam):**

{{TABLE_AR}}

**Human evaluation (mean 1–5):**

{{HUMAN_EVAL}}

**Qualitative examples** are in `results/qualitative_comparison.csv` (notebook 04, section 4). [TEAM: paste ≥ 3 good and ≥ 3 bad examples per language and explain each failure.]

## 7. Model Comparison
**Efficiency and cost:**

{{TABLE_EFFICIENCY}}

**Facts extracted from the results:**

{{FACTS}}

[TEAM: answer each question using the tables above]
1. *Which model achieved the best results?* [TEAM]
2. *Traditional model vs. Transformer-based models?* [TEAM]
3. *Pretrained model vs. the others?* [TEAM]
4. *Effect of architecture on the outputs (length, diversity, repetition, language consistency)?* [TEAM]
5. *Training time and computational requirements?* [TEAM]
6. *Main training challenges?* [TEAM]
7. *Limitations observed in each model?* [TEAM]

## 8. Conclusion
[TEAM: key findings, what you would do with more data/compute, e.g. dialect data, multi-turn context, larger pretrained model, better decoding/reranking.]

---
## 9. Optional extensions (bonus)
**Interactive application (`app/app.py`, Gradio).** Free-text chat in English/Arabic, model selector (each of the three models or *compare all*), decoding strategy and temperature controls, replies from the real trained checkpoints. See `docs/APP_DOCUMENTATION.md`. [TEAM: add screenshots.]

**Documentation RAG chatbot (`rag/rag_chatbot.py`).** The documentation is split into sections, indexed with TF-IDF (uni+bi-grams, titles up-weighted), the best section is retrieved for a question and the answer is built from its best-matching sentences (extractive, hence grounded), with the source section returned; out-of-scope questions are refused. Demonstration: `python rag/rag_chatbot.py`. Limitation: lexical retrieval can pick a wrong section for paraphrased questions. [TEAM: add the retrieval examples.]

## References
- Li et al. (2017). *DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset.* IJCNLP.
- Rashkin et al. (2019). *Towards Empathetic Open-domain Conversation Models.* ACL. (Arabic version: `arbml/arabic_empathetic_conversations`.)
- Bahdanau, Cho, Bengio (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR.
- Cho et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder.* EMNLP.
- Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS.
- Xue et al. (2021). *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer.* NAACL.
- Kudo & Richardson (2018). *SentencePiece.* EMNLP demos. · Sennrich et al. (2016) BPE. · Holtzman et al. (2020) nucleus sampling.
- Libraries: PyTorch, Hugging Face Transformers/Datasets, SacreBLEU, scikit-learn, Gradio.

## Declaration of AI-tool use
[TEAM: state exactly how AI assistants were used (e.g. "an LLM helped draft the code skeleton of the repository, the notebooks and this report template; the team reviewed, ran and modified it, and can explain every part"). This declaration is required by the course and must also appear in README.md.]

## Individual contributions
| Member | Code / experiments owned | Analysis owned |
|---|---|---|
| [TEAM] | | |
