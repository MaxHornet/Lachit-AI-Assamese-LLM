<div align="center">

# LACHIT — Conversational AI for Assamese

**An Assamese conversational assistant built on Google Gemma 4 E4B (QLoRA) + Cross-Script Hybrid RAG**

[![Base Model](https://img.shields.io/badge/Model-Gemma%204%20E4B-4285F4?style=flat-square&logo=google)](https://huggingface.co/unsloth/gemma-4-E4B-it)
[![Fine-Tuning](https://img.shields.io/badge/Fine--Tuning-Unsloth%204--bit%20QLoRA-FF6F00?style=flat-square)](https://github.com/unslothai/unsloth)
[![Dataset](https://img.shields.io/badge/Cleaned%20SFT-56%2C579%20Rows-2EA44F?style=flat-square)](processed_dataset/dataset_summary.json)
[![RAG KB](https://img.shields.io/badge/RAG%20KB-1%2C103%20Entries-8A2BE2?style=flat-square)](processed_dataset/assamese_rag_kb.jsonl)
[![Platform](https://img.shields.io/badge/Training-Google%20Colab%20Free%20T4-F9AB00?style=flat-square&logo=googlecolab)](Gemma4_E4B_Assamese_v1_RAG_Colab.ipynb)
[![Institution](https://img.shields.io/badge/The%20Assam%20Kaziranga%20University-CSE%202026-0A66C2?style=flat-square)](LACHIT_Presentation_v6.pptx)

*Named after the Ahom general **Lachit Borphukan** — developed at the Department of Computer Science and Engineering, The Assam Kaziranga University.*

</div>

---

## Table of Contents
- [Why LACHIT?](#why-lachit)
- [Architecture](#architecture)
- [Key Findings: Why v1 + RAG Beat Weights-Only Stage-2](#key-findings-why-v1--rag-beat-weights-only-stage-2)
- [Repository Structure](#repository-structure)
- [Datasets & Cleaning Pipeline](#datasets--cleaning-pipeline)
- [Quickstart: Running Lachit(AI) on Google Colab](#quickstart-running-lachitai-on-google-colab)
- [Rebuilding Datasets & RAG KB Locally](#rebuilding-datasets--rag-kb-locally)
- [Evaluation & Sample Conversations](#evaluation--sample-conversations)
- [Phase-I Status vs. Phase-II Roadmap](#phase-i-status-vs-phase-ii-roadmap)
- [Team & Acknowledgments](#team--acknowledgments)
- [References](#references)

---

## Why LACHIT?

Assamese is spoken by roughly **15 million people**, yet remains heavily underserved in modern open-source LLMs:

1. **Scattered & noisy data:** Public Assamese corpora are fragmented across mismatched schemas, duplicate archives, and web scrapes with heavy **Bengali-script leakage** (`র` instead of Assamese `ৰ`, `ব` instead of `ৱ`).
2. **Translation bias:** Machine-translated instruction datasets sound unnatural and miss Assam's history, culture, institutions, and current events.
3. **Surface fluency without local facts:** Our baseline evaluation of **Navarasa 2.0 (Gemma 2B)** across 14 Assamese prompts (`dataset/results of indic narvama by deafult.csv`) showed grammatical Assamese text paired with severe factual hallucinations:

| Prompt Topic | Baseline Model (Navarasa 2.0) | Expected Fact |
|---|---|---|
| **Bihu** | *"A type of temple..."* | Assam's main traditional festival |
| **Kaziranga** | *"Located in South America / Canada..."* | National Park in Assam, India |
| **Srimanta Sankardev** | *"An ancient Roman god..."* | 15th–16th century Assamese saint & scholar |
| **Independence Day** | *"15 March"* | 15 August |
| **Assamese Fish Curry** | *"Maple cider, nutmeg..."* | Local Assamese ingredients |

**LACHIT** addresses this in two parts:
1. A **cleaned, deduplicated, Unicode-normalized Assamese SFT dataset** (`56,579` total pairs / `12,000` Colab starter split).
2. A **two-component conversational model (`Lachit(AI)`)**: **Gemma 4 E4B** fine-tuned with 4-bit QLoRA (`v1`) for natural Assamese fluency + a zero-dependency **cross-script Hybrid RAG retriever** (`1,103` verified entries) for exact factual accuracy.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["1. Data & Training Pipeline"]
        Raw["Raw Assamese Sources (JSON, Parquet, CSV, TXT)"] --> Clean["prepare_assamese_sft.py\n(NFC, Dedupe, No-Input & Llama-3 Strip)"]
        Clean --> SFT["assamese_sft_colab_starter.jsonl\n(12,000 rows)"]
        SFT --> Train["4-bit QLoRA on Colab T4\n(unsloth/gemma-4-E4B-it -> v1 LoRA)"]
        KB_Src["newdata (169) + Assam GK (534)\n+ Proverbs (400)"] --> BuildKB["assamese_rag.py --build"]
        BuildKB --> KB["assamese_rag_kb.jsonl\n(1,103 entries)"]
    end

    subgraph Runtime["2. Lachit(AI) Inference Pipeline"]
        User["User Query\n(Assamese / Romanized / English)"] --> Ret["assamese_rag.py\n(TF-IDF + Suffix Stemmer + Alias Tags + Char 4-grams)"]
        KB --> Ret
        Ret -->|"Top-k <= 3 hits (score >= 0.40)"| Prompt["System Prompt + Grounded Context"]
        Ret -->|"No match / Reading QA passage"| Plain["System Prompt + Direct Query"]
        Prompt --> Model["Gemma 4 E4B + v1 LoRA"]
        Plain --> Model
        Train -.-> Model
        Model --> Out["Lachit(AI) Assamese Response"]
    end
```

### How the Hybrid Retriever Works (`assamese_rag.py`)
- **Zero external dependencies:** Uses only Python's standard library (`json`, `math`, `re`, `unicodedata`, `collections`).
- **Cross-script matching:** Normalizes Assamese digits (`০-৯` → `0-9`), strips common Assamese case/plural suffixes (`-ৰ`, `-ত`, `-ক`, `-সমূহ`, `-বোৰ`, etc.), and maps Romanized Assamese (`as-Latn`) and English terms onto shared canonical tags (e.g., `kaziranga`/`ku`/`কাজিৰঙা`, `zubeen`/`জুবিন`, `dean`/`ডীন`, `ucc`/`অভিন্ন`).
- **Sub-clause & multi-turn support:** Splits compound questions (`"আৰু"` / `"and"`) so multi-part queries pull all relevant facts, and anchors short follow-up questions with the previous user turn.
- **Temporal & relevance guards:** Applies a `0.55×` penalty when a query specifies a year (e.g., `২০২৬`) and a KB title specifies a different year (`২০২১`), skips KB lookup when the user already supplies an `অনুচ্ছেদ:` reading passage, and suppresses low-confidence hits below `0.40` so general essays and science questions stay unpolluted.

---

## Key Findings: Why `v1` + RAG Beat Weights-Only Stage-2

We empirically compared three configurations on a free Google Colab **Tesla T4 (15 GB VRAM)** (full logs preserved in [notebook_details.txt](notebook_details.txt)):

| Configuration | Training Data | Steps / Time (T4) | Final Train Loss | Final Val Loss | Outcome |
|---|---|---|---|---|---|
| **Stage-1 (`v1`)** | `12,000` starter rows (packed → `2,957` seqs, 1 epoch) | `1,479` steps (`1h 49m 46s`) | `1.2602` | **`1.2371`** | Clean Assamese fluency, Reading QA, and proverbs; lacked 2025–2026 `newdata` facts |
| **Stage-2 (`v2_fast`)** | `208` rows (`172` `newdata` + `36` replay, 6 epochs, `lr=2.5e-4`) | `312` steps (`21m 55s`) | `0.0504` | `2.7120` | Severe overfitting: mixed up entity roles, emitted a Sinhala char (`නි`), broke general essays into gibberish |
| **`v1` + Hybrid RAG (`Lachit(AI)`)** | `v1` adapter + `1,103`-entry KB | **0 min extra training** | — | — | **22 / 22** test accuracy, `0` Bengali-script errors, full natural Assamese sentences |

**Core takeaway:** Trying to cram hundreds of proper nouns, dates, and seat counts solely into 4-bit LoRA weights (`0.53%` trainable parameters) either under-binds entities or degrades general Assamese fluency. Keeping **`v1` LoRA for Assamese fluency** and **RAG for exact factual grounding** solved both problems—and allows updating facts in [assamese_rag_kb.jsonl](processed_dataset/assamese_rag_kb.jsonl) without retraining.

---

## Repository Structure

```text
.
├── README.md                                  # Project documentation
├── LACHIT_Presentation_v6.pptx                # Final project presentation (21 slides)
├── prepare_assamese_sft.py                    # Cleans, deduplicates & builds SFT JSONL splits
├── prepare_stage2_sft.py                      # Builds Stage-2 & fast Stage-2 continued-SFT datasets
├── assamese_rag.py                            # Zero-dependency KB builder & cross-script RAG retriever
├── Gemma4_E4B_Assamese_Colab.ipynb            # Stage-1 QLoRA training + v1 reload & chat notebook
├── Gemma4_E4B_Assamese_Stage2_Colab.ipynb     # Stage-2 fast continued QLoRA notebook
├── Gemma4_E4B_Assamese_v1_RAG_Colab.ipynb     # Recommended: Lachit(AI) (v1 + RAG) eval & chat
├── notebook_details.txt                       # Extracted cells & logs from Colab runs (1,091 lines)
├── notebookdata/                              # Executed Colab notebooks with saved cell outputs
├── processed_dataset/
│   ├── assamese_rag_kb.jsonl                  # Consolidated RAG KB (1,103 entries, 691.8 KB)
│   ├── assamese_sft_colab_starter.jsonl       # Balanced starter SFT split (12,000 rows, 19.55 MB)
│   ├── assamese_sft_full.jsonl                # Full deduplicated SFT split (56,579 rows, 109.51 MB)
│   ├── assamese_sft_val.jsonl                 # Disjoint validation split (1,000 rows, 1.88 MB)
│   ├── assamese_sft_stage2.jsonl              # Stage-2 mix (2,500 rows)
│   ├── assamese_sft_stage2_fast.jsonl         # Fast Stage-2 mix (208 rows)
│   ├── dataset_summary.json                   # SFT split statistics
│   ├── stage2_dataset_summary.json            # Stage-2 split statistics
│   └── stage2_fast_dataset_summary.json       # Fast Stage-2 split statistics
└── dataset/                                   # Raw source datasets (including dataset/newdata/)
```

---

## Datasets & Cleaning Pipeline

### 1. SFT Datasets Built by `prepare_assamese_sft.py`
Every record is Unicode **NFC-normalized**, formatted into Gemma 4 `messages` (`user` / `assistant`), and deduplicated (notably collapsing ~5× duplication in `Assamese.json` from `43,654` raw entries down to `8,736` unique Assamese pairs):

| Output File | Rows | Size | Sources & Notes |
|---|---:|---:|---|
| [assamese_sft_full.jsonl](processed_dataset/assamese_sft_full.jsonl) | **56,579** | 109.5 MB | `bilingual_parquet_train` (41,528), `Assamese.json` (8,736), `assamese_all_sentences_v2` (2,802), `combined_dataset` verified QA (2,226), `Assam_GK` (534), `phokora_jojona` (400), `great_ppl` (283), `Folktales` (70) |
| [assamese_sft_colab_starter.jsonl](processed_dataset/assamese_sft_colab_starter.jsonl) | **12,000** | 19.6 MB | **6,080 curated** native/parallel rows + **5,920 general** instructions (`p50=432`, `p95=1,697`, `max=3,491` chars) |
| [assamese_sft_val.jsonl](processed_dataset/assamese_sft_val.jsonl) | **1,000** | 1.9 MB | Disjoint holdout from `test-00000-of-00001.parquet` (`0` overlap with train) |

**Key cleanups performed during auditing:**
- Stripped pre-baked **Llama-3 chat tags** (`<|begin_of_text|><|start_header_id|>...`) and English intermediate CoT scaffolding from `train/test-00000-of-00001.parquet`, keeping clean Assamese instructions & responses.
- Dropped row `0` literal header (`নিৰ্দেশনা / ইনপুট / আউটপুট`), empty/non-Assamese outputs, `nan` inputs, and translated `<noinput>` placeholders (`কোনো ইনপুট নাই`, `নইনপুট`, etc.).
- **Excluded noisy raw/broken files from SFT:** `tokenized_dataset.jsonl` (only 7 unique lines repeated 20×), `unified_dataset.csv` / `assamese_emotions.xlsx` (inter-character spacing corruption like `'মা ত্ ৰ'`), `results of indic narvama by deafult.csv` (eval log), `Weikipidia.xml.bz2`, SQLite Xobdo DBs, and raw web CPT parquets (`train-00000..00003.parquet`) with heavy Bengali `র` leakage.

### 2. RAG Knowledge Base (`assamese_rag_kb.jsonl` — 1,103 Entries)
Built by `python assamese_rag.py --build`:
- **`newdata`** (`169` conversations from `dataset/newdata/assamese_dataset_annotated.jsonl`): Kaziranga University faculty/academics/NAAC (`40`), Zubeen Garg biography/music/films/quotes/news (`49`), 2020–2026 Assam current events & GK (`79`), and `1` meta entry — including `15` Romanized Assamese (`as-Latn`) and `3` English queries, all answered in Assamese with `0` Bengali `র`.
- **`assam_gk`** (`534` entries from `dataset/Assam_general_knowledge.json`): Assam history, geography, wildlife, districts, and culture.
- **`phokora_jojona`** (`400` entries from `dataset/assamese_phokora_jojona_.json`): Assamese proverbs and idioms with meanings.

---

## Quickstart: Running Lachit(AI) on Google Colab

### 1. Prepare Google Drive
Upload your trained `v1` adapter and the two lightweight RAG files into your Google Drive using this exact folder structure:

```text
MyDrive/
└── assamese_gemma4/
    ├── gemma4_assamese_lora/          # Trained v1 LoRA folder (adapter_config.json, adapter_model.safetensors, ...)
    └── processed_dataset/
        ├── assamese_rag.py            # Retriever module (from repo root)
        └── assamese_rag_kb.jsonl      # 1,103-entry KB (691.8 KB)
```

> **Tip:** If you extract `gemma4_assamese_lora` from a `.zip`, ensure `adapter_config.json` sits directly inside `MyDrive/assamese_gemma4/gemma4_assamese_lora/` rather than in a double-nested subfolder.

### 2. Run in Colab (Free T4 GPU)
1. Upload and open [Gemma4_E4B_Assamese_v1_RAG_Colab.ipynb](Gemma4_E4B_Assamese_v1_RAG_Colab.ipynb) in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run **Cells `# 1` → `# 2` → `# 3`** to install dependencies (`unsloth`, `transformers==5.5.0`, `bitsandbytes`, etc.), mount Drive, and load **Lachit(AI)** (`v1` + RAG).
4. *(Optional)* Run **Cell `# 4`** to execute all 22 automated benchmark prompts.
5. Run **Cell `# 5`** to start an interactive multi-turn Assamese chat (`clear` resets history, `exit` quits).

### 3. Re-training Stage-1 (`v1`) From Scratch (Optional)
If you want to retrain the QLoRA adapter yourself:
1. Upload `processed_dataset/assamese_sft_colab_starter.jsonl` and `processed_dataset/assamese_sft_val.jsonl` to `MyDrive/assamese_gemma4/processed_dataset/`.
2. Open [Gemma4_E4B_Assamese_Colab.ipynb](Gemma4_E4B_Assamese_Colab.ipynb) on a T4 GPU (`load_in_4bit=True`, `max_seq_length=1024`, `r=16`, `train_on_responses_only` on `<|turn>user\n` / `<|turn>model\n`).
3. Training takes ~1h 50m and saves checkpoints every 100 steps to Google Drive (`RESUME_FROM_CHECKPOINT=True`).

---

## Rebuilding Datasets & RAG KB Locally

Requires **Python 3.11+**:

```bash
# 1. Build cleaned full, starter (12k), and validation (1k) SFT JSONL splits (requires pyarrow)
python prepare_assamese_sft.py

# 2. (Optional) Build Stage-2 & fast Stage-2 splits
python prepare_stage2_sft.py

# 3. Build consolidated RAG knowledge base (zero external dependencies)
python assamese_rag.py --build
```

---

## Evaluation & Sample Conversations

In our 22-case evaluation of **`v1` + Hybrid RAG (`Lachit(AI)`)** on a Colab T4 GPU:
- **22 / 22** answers generated in clean, natural Assamese script (**0** Bengali `র`/`ব` substitution errors).
- **20 / 20** factual queries retrieved a relevant KB passage above `0.40` (top similarity scores ranged from `0.42` to `0.96`, average `0.76`; `17 / 20` above `0.60`).
- **2 / 2** open-ended/non-KB tasks (user-provided Reading QA and 5-sentence Assam essay) cleanly bypassed RAG (`RAG=[]`).
- **Team evaluation rating:** **4.8 / 5** average (accuracy `4.95 / 5`, fluency `4.7 / 5`).

### Sample Real Outputs (`Gemma4_E4B_Assamese_v1_RAG_Colab.ipynb`)

<details>
<summary><b>Click to expand verified single-turn, Romanized, combined-fact, and multi-turn outputs</b></summary>

1. **Combined Multi-Part Query (`RAG=['newdata:asm-0101', 'newdata:asm-0121', 'newdata:asm-0076']`)**
   - **User:** `কাজিৰঙা বিশ্ববিদ্যালয়ৰ স্কুল অৱ ইঞ্জিনিয়াৰিং এণ্ড টেকন'লজী (SET)-ৰ ডীন কোন আৰু NAAC গ্ৰেড কিমান?`
   - **Lachit(AI):** `অধ্যাপক (ড°) শ্ৰাৱণ কুমাৰ হৈছে কাজিৰঙা বিশ্ববিদ্যালয়ৰ স্কুল অৱ ইঞ্জিনিয়াৰিং এণ্ড টেকন'লজী (SET)-ৰ বৰ্তমানৰ ডীন আৰু এই বিশ্ববিদ্যালয়খনে NAAC-ৰ প্ৰথম চক্ৰৰ মূল্যায়নত B++ গ্ৰেড লাভ কৰিছে।`

2. **2026 Election Seats Disambiguation (`RAG=['newdata:asm-0140', 'newdata:asm-0136', 'newdata:asm-0130']`)**
   - **User:** `২০২৬ চনৰ অসম বিধানসভা নিৰ্বাচনত NDA-য়ে কিমানটা আসন লাভ কৰিছিল আৰু BJP-য়ে অকলেই কিমানটা পাইছিল?`
   - **Lachit(AI):** `২০২৬ চনৰ অসম বিধানসভা নিৰ্বাচনত NDA-য়ে মুঠ ১০২টা আসন লাভ কৰিছিল আৰু বিজেপি-য়ে অকলেই ৮২টা আসন লাভ কৰিছিল।`

3. **Romanized Assamese Input → Pure Assamese Script (`RAG=['newdata:asm-0003']`)**
   - **User:** `Lovlina Borgohain Asian Games 2026 t gold paise neki?`
   - **Lachit(AI):** `হয়, পাইছে। ২০২৬ চনৰ ২ অক্টোবৰত আইচি-নাগোয়া এছিয়ান গেমছত মহিলাৰ ৭৫ কেজি শাখাৰ ফাইনেলত লাভলীনা বৰগোহাঞিয়ে চীনৰ বাও জিয়িক ৫-০ ব্যৱধানত হৰুৱাই সোণৰ পদক জিকে।`

4. **Multi-Turn Election Follow-Up**
   - **Turn 1:** `২০২৬ চনৰ অসম নিৰ্বাচনত কোন জয়ী হ'ল?` → `২০২৬ চনৰ অসম বিধানসভা নিৰ্বাচনত বিজেপিৰ নেতৃত্বাধীন এনডিএ-য়ে ১২৬টাৰ ভিতৰত ১০২টা আসন লাভ কৰি একেৰাহে তৃতীয়বাৰৰ বাবে চৰকাৰ গঠন কৰে।`
   - **Turn 2:** `মুখ্যমন্ত্ৰী কোন হ'ল?` → `অসমৰ বৰ্তমানৰ মুখ্যমন্ত্ৰী ড° হিমন্ত বিশ্ব শৰ্মা।`
   - **Turn 3:** `নতুন চৰকাৰে প্ৰথমে কি আইন আনিলে?` → `নতুন বিধানসভাৰ প্ৰথম অধিৱেশনতে ২০২৬ চনৰ ২৭ মে'ত অভিন্ন দেৱানী বিধি (UCC) বিধেয়ক গৃহীত হয়।`

5. **Open-Ended Creative Writing (`RAG=[]`)**
   - **User:** `অসমৰ প্ৰাকৃতিক সৌন্দৰ্যৰ বিষয়ে ৫টা সহজ অসমীয়া বাক্য লিখা।`
   - **Lachit(AI):** `১) অসম ভাৰতবৰ্ষৰ এক সুন্দৰ ৰাজ্য। ২) ইয়াৰ পৰ্বতমালা, নদী, হ্ৰদ আৰু অৰণ্যৰে ভৰপূৰ। ৩) অসমৰ পাহাৰবোৰ গছ-গছনিৰে আগুৰি আছে। ৪) এই ৰাজ্যখনৰ নদীবোৰেও মনোমোহা দৃশ্য সৃষ্টি কৰে। ৫) অসমৰ প্ৰাকৃতিক সৌন্দৰ্যই মানুহক আকৰ্ষিত কৰে।`

</details>

---

## Phase-I Status vs. Phase-II Roadmap

- **Completed (Phase-I — in this repo):**
  - Baseline evaluation of Navarasa 2.0 on Assamese prompts.
  - Automated cleaning, deduplication, and SFT dataset generation (`56,579` full / `12,000` starter / `1,000` val).
  - QLoRA fine-tuning of Gemma 4 E4B on free Colab T4 (`v1` adapter + Stage-2 ablation logs).
  - Zero-dependency cross-script RAG prototype (`assamese_rag.py` + `1,103`-entry KB) and `Lachit(AI)` Colab notebook.
- **Planned (Phase-II ):**
  - Full 100-prompt native-speaker blind evaluation.
  - `Q4_K_M` GGUF conversion (~5 GB) for local CPU execution with `llama.cpp` and standalone Gradio web UI deployment.
  - Expanding native-reviewed Q&A pairs (10,000+ target) and full Assam RAG coverage.
  - Multimodal Assamese voice (ASR + TTS) and image understanding using Gemma 4 E4B's native audio/vision encoders, plus E2B (mobile) and 31B variants.

---


## References

- **Gemma 4:** Gemma Team, Google DeepMind, *"Gemma 4 technical report"*, arXiv:2607.02770 (2026).
- **Unsloth / QLoRA / LoRA:** Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs"*, NeurIPS 2023; Hu et al., *"LoRA"*, ICLR 2022.
- **RAG:** Lewis et al., *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"*, NeurIPS 2020.
- **Assamese NLP Sources:** Tamang & Bora (arXiv:2410.11291, 2024); `ai4bharat/IndicVoices` (ACL 2024); `Assam_general_knowledge.json`; `assamese_phokora_jojona_.json`; Tatoeba; Xobdo; Navarasa 2.0 (baseline).
