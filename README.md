# Email Generation Assistant

An LLM-powered email generation assistant with a custom evaluation pipeline comparing Llama 3.3 70B vs Llama 3.1 8B on Groq.

## Features

- **Email Generation**: Takes intent, key facts, and tone → produces professional emails
- **Advanced Prompting**: Few-Shot + Role-Playing technique for high-quality output
- **Custom Evaluation**: 3 metrics (Fact Inclusion, Tone Alignment, Structure & Conciseness)
- **Model Comparison**: Side-by-side evaluation of Llama 3.3 70B vs Llama 3.1 8B
- **Web Interface**: FastAPI backend with clean HTML frontend

## Setup

### Prerequisites

- Python 3.12+
- Groq API key ([Get one here](https://console.groq.com/keys))

### Installation

```bash
git clone https://github.com/1morshed1/email-gen-eval.git
cd email-gen-eval
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Edit .env with your Groq API key
```

## Usage

### Web Interface

```bash
uvicorn src.api.main:app --reload --port 8000
```

Open http://localhost:8000 in your browser.

### Run Evaluation

```bash
python -m src.evaluator.runner
```

Results are saved to `results/evaluation_report.json` and `results/evaluation_report.csv`.

### Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
├── src/
│   ├── generator/       # Email generation (prompts, engine, models)
│   ├── evaluator/       # Custom metrics, LLM judge, evaluation runner
│   ├── api/             # FastAPI backend + static frontend
│   └── config.py        # Environment configuration
├── data/                # 10 test scenarios + reference emails
├── results/             # Generated evaluation reports
└── tests/               # Unit tests
```

## Evaluation Results

| Model | Fact Inclusion | Tone Alignment | Structure | Overall |
|-------|---------------|----------------|-----------|---------|
| Llama 3.3 70B | 0.933 | 0.950 | 0.890 | 0.924 |
| Llama 3.1 8B | 0.933 | 0.950 | 0.895 | 0.926 |

Both models perform comparably on email generation. The 8B model slightly edges out the 70B on structure scores, suggesting that for well-constrained generation tasks like email writing, smaller models can match larger ones.

## Evaluation Metrics

| Metric | Method | Description |
|--------|--------|-------------|
| Fact Inclusion (0-1) | LLM-as-Judge | Checks if all key facts appear in generated email |
| Tone Alignment (0-1) | LLM-as-Judge | Rates tone match on 1-5 scale (normalized) |
| Structure & Conciseness (0-1) | Hybrid (40% programmatic, 60% LLM) | Checks greeting, closing, paragraph count, word count, clarity |

## Tech Stack

- **Python 3.12** + LangChain
- **Llama 3.3 70B** (primary model via Groq)
- **Llama 3.1 8B** (comparison model via Groq)
- **FastAPI** + Uvicorn
- **Pydantic** for data validation
