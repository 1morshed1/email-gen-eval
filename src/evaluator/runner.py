# src/evaluator/runner.py
import json
import csv
import os
from pathlib import Path

from src.generator.engine import generate_email
from src.generator.models import EmailRequest, Tone
from src.evaluator.metrics import (
    fact_inclusion_score,
    tone_alignment_score,
    structure_conciseness_score,
)

DATA_DIR = Path(__file__).parent.parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent.parent / "results"


def load_scenarios() -> list[dict]:
    with open(DATA_DIR / "scenarios.json") as f:
        return json.load(f)


def load_references() -> list[dict]:
    with open(DATA_DIR / "reference_emails.json") as f:
        return json.load(f)


def run_evaluation(models: list[str] = None) -> dict:
    if models is None:
        models = ["llama-70b", "llama-8b"]

    scenarios = load_scenarios()
    references = load_references()
    ref_map = {r["id"]: r for r in references}

    all_results = []

    for model_name in models:
        print(f"\n{'='*60}")
        print(f"Running evaluation for: {model_name.upper()}")
        print(f"{'='*60}")

        for scenario in scenarios:
            print(f"  Scenario {scenario['id']}: {scenario['intent'][:50]}...")

            request = EmailRequest(
                intent=scenario["intent"],
                key_facts=scenario["key_facts"],
                tone=Tone(scenario["tone"]),
            )

            response = generate_email(request, model_name=model_name)

            fact_score = fact_inclusion_score(response.body, scenario["key_facts"])
            tone_score = tone_alignment_score(response.body, scenario["tone"])
            structure_score = structure_conciseness_score(response.body)

            result = {
                "model": model_name,
                "scenario_id": scenario["id"],
                "intent": scenario["intent"],
                "tone": scenario["tone"],
                "subject_line": response.subject_line,
                "generated_body": response.body,
                "reference_subject": ref_map[scenario["id"]]["subject_line"],
                "generation_time": response.generation_time,
                "fact_inclusion_score": round(fact_score, 4),
                "tone_alignment_score": round(tone_score, 4),
                "structure_conciseness_score": round(structure_score, 4),
                "average_score": round(
                    (fact_score + tone_score + structure_score) / 3, 4
                ),
            }
            all_results.append(result)

            print(f"    Fact: {fact_score:.2f} | Tone: {tone_score:.2f} | Structure: {structure_score:.2f}")

    report = build_report(all_results, models)
    save_results(all_results, report)
    print_summary(report)

    return report


def build_report(results: list[dict], models: list[str]) -> dict:
    report = {"models": {}, "results": results}

    for model_name in models:
        model_results = [r for r in results if r["model"] == model_name]
        n = len(model_results)

        avg_fact = sum(r["fact_inclusion_score"] for r in model_results) / n
        avg_tone = sum(r["tone_alignment_score"] for r in model_results) / n
        avg_structure = sum(r["structure_conciseness_score"] for r in model_results) / n
        avg_overall = sum(r["average_score"] for r in model_results) / n

        report["models"][model_name] = {
            "avg_fact_inclusion": round(avg_fact, 4),
            "avg_tone_alignment": round(avg_tone, 4),
            "avg_structure_conciseness": round(avg_structure, 4),
            "avg_overall": round(avg_overall, 4),
            "num_scenarios": n,
        }

    return report


def save_results(results: list[dict], report: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(RESULTS_DIR / "evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    csv_fields = [
        "model", "scenario_id", "intent", "tone",
        "fact_inclusion_score", "tone_alignment_score",
        "structure_conciseness_score", "average_score",
        "generation_time",
    ]
    with open(RESULTS_DIR / "evaluation_report.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {RESULTS_DIR}/")


def print_summary(report: dict):
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<12} {'Fact':>8} {'Tone':>8} {'Structure':>10} {'Overall':>9}")
    print("-" * 50)

    for model_name, stats in report["models"].items():
        print(
            f"{model_name:<12} "
            f"{stats['avg_fact_inclusion']:>8.4f} "
            f"{stats['avg_tone_alignment']:>8.4f} "
            f"{stats['avg_structure_conciseness']:>10.4f} "
            f"{stats['avg_overall']:>9.4f}"
        )

    models = list(report["models"].keys())
    if len(models) == 2:
        a, b = models
        sa = report["models"][a]["avg_overall"]
        sb = report["models"][b]["avg_overall"]
        winner = a if sa > sb else b
        print(f"\nWinner: {winner.upper()}")


if __name__ == "__main__":
    run_evaluation()
