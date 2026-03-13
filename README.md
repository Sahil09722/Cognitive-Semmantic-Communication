# Cognitive Semantic Communication using Knowledge Graphs
Implementation blueprint for a knowledge graph-driven cognitive semantic communication system inspired by:
"Cognitive Semantic Communication Systems Driven by Knowledge Graph"
## Features
- Text to Knowledge Graph semantic alignment
- Knowledge Graph embedding (ComplEx via PyKEEN)
- Semantic symbol encoding and channel transmission
- Channel simulation (BSC / AWGN / Rayleigh)
- Semantic correction using KG embedding inference
- Triplet to text generation using T5
- Semantic similarity evaluation with Sentence-BERT
## Repository Layout
- `src/main.py`: end-to-end pipeline entrypoint
- `src/text2kg/aligner.py`: sentence to triplet extraction
- `src/kg_embedding/train_complex.py`: ComplEx training helpers
- `src/semantic/`: encode, decode, and correction modules
- `src/channels/`: BSC, AWGN, Rayleigh channel simulators
- `src/generation/kg2text_t5.py`: KG-to-text generation
- `src/evaluation/semantic_similarity.py`: embedding similarity metric
- `src/utils/`: dataset and graph utilities
- `experiments/`: compression, channel robustness, and multi-user tests
## Setup
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
## Data
Place datasets under:
- `data/yago3-10/{train.txt,valid.txt,test.txt}`
- `data/webnlg/{train.json,test.json}`
Each KG file should contain whitespace-separated triplets:
```text
head relation tail
```
## Run End-to-End Pipeline
```bash
python src/main.py --sentence "Paris is the capital of France"
```
Optional flags:
```bash
python src/main.py --channel BSC --error-probability 0.1
python src/main.py --channel AWGN --snr 8.0
python src/main.py --channel RAYLEIGH
python src/main.py --no-generator
```
## Experiments
```bash
python experiments/compression_test.py
python experiments/channel_test.py
python experiments/multiuser_test.py
```
## Notes
- If datasets are unavailable, scripts fall back to small demo triplets so code paths remain executable.
- Training ComplEx on full YAGO3-10 is compute-intensive; start with fewer epochs for quick validation.
- The default T5 model (`t5-base`) is used for generation and may require a GPU for fast inference.
