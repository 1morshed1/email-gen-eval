# Email Generation Assistant

An LLM-powered email generation assistant with a custom evaluation pipeline comparing Gemini vs Groq (Llama 3).

## Features

- **Email Generation**: Takes intent, key facts, and tone → produces professional emails
- **Advanced Prompting**: Few-Shot + Role-Playing technique for high-quality output
- **Custom Evaluation**: 3 metrics (Fact Inclusion, Tone Alignment, Structure & Conciseness)
- **Model Comparison**: Side-by-side evaluation of Gemini vs Groq/Llama 3
- **Web Interface**: FastAPI backend with clean HTML frontend

## Setup

### Prerequisites

- Python 3.12+
- Gemini API key ([Get one here](https://aistudio.google.com/apikey))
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
# Edit .env with your API keys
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

## Evaluation Metrics

| Metric | Method | Description |
|--------|--------|-------------|
| Fact Inclusion (0-1) | LLM-as-Judge | Checks if all key facts appear in generated email |
| Tone Alignment (0-1) | LLM-as-Judge | Rates tone match on 1-5 scale (normalized) |
| Structure & Conciseness (0-1) | Hybrid (40% programmatic, 60% LLM) | Checks greeting, closing, paragraph count, word count, clarity |

## Tech Stack

- **Python 3.12** + LangChain
- **Gemini 2.0 Flash** (primary model)
- **Groq / Llama 3.3 70B** (comparison model)
- **FastAPI** + Uvicorn
- **Pydantic** for data validation
