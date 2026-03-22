from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .ingest import build_index, load_index, save_index
from .llm import generate_answer
from .retrieval import render_context, retrieve_baseline, retrieve_pruned

app = typer.Typer(help="Education Tutor for Remote India")
console = Console()


def _index_ready(index_dir: Path) -> bool:
    required = ["chunks.json", "vectorizer.pkl", "matrices.pkl"]
    return all((index_dir / name).exists() for name in required)


@app.command()
def ingest(
    pdf_dir: Path = typer.Option(Path("data/pdfs"), help="Directory containing textbook PDFs"),
    index_dir: Path = typer.Option(Path("data/index"), help="Directory where index will be saved"),
    chunk_size: int = typer.Option(220, help="Words per chunk"),
    overlap: int = typer.Option(40, help="Overlapping words between chunks"),
) -> None:
    if not pdf_dir.exists():
        console.print(f"[red]PDF directory not found:[/red] {pdf_dir}")
        raise typer.Exit(code=1)

    pdf_count = len(list(pdf_dir.glob("*.pdf")))
    if pdf_count == 0:
        console.print(f"[yellow]No PDF files found in {pdf_dir}.[/yellow]")
        console.print("Add textbook PDFs first, then run ingest again.")
        raise typer.Exit(code=0)

    try:
        index = build_index(pdf_dir=pdf_dir, chunk_size=chunk_size, overlap=overlap)
        save_index(index=index, index_dir=index_dir)
    except Exception as exc:
        console.print(f"[red]Ingestion failed:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[green]Ingestion complete.[/green] Chunks: {len(index.chunks)} | Chapters: {len(index.chapter_names)}")


@app.command()
def ask(
    question: str = typer.Option(..., help="Student question"),
    mode: str = typer.Option("pruned", help="baseline or pruned"),
    index_dir: Path = typer.Option(Path("data/index"), help="Saved index directory"),
    model: str = typer.Option("gpt-4o-mini", help="LLM model name for cost estimation/API"),
    top_k_chunks: int = typer.Option(8, help="Number of chunks in context"),
    top_n_chapters: int = typer.Option(3, help="Only for pruned mode"),
) -> None:
    if mode not in {"baseline", "pruned"}:
        console.print("[red]Invalid mode.[/red] Use 'baseline' or 'pruned'.")
        raise typer.Exit(code=1)

    if not _index_ready(index_dir):
        console.print(f"[yellow]Index not found in {index_dir}.[/yellow]")
        console.print("Run: edu-tutor ingest --pdf-dir data/pdfs --index-dir data/index")
        raise typer.Exit(code=0)

    try:
        index = load_index(index_dir=index_dir)
    except Exception as exc:
        console.print(f"[red]Could not load index:[/red] {exc}")
        raise typer.Exit(code=1)

    if mode == "baseline":
        retrieval = retrieve_baseline(index=index, question=question, top_k_chunks=top_k_chunks)
    else:
        retrieval = retrieve_pruned(
            index=index,
            question=question,
            top_n_chapters=top_n_chapters,
            top_k_chunks=top_k_chunks,
        )

    context = render_context(retrieval.chunks)
    try:
        answer, usage = generate_answer(model=model, question=question, context=context)
    except Exception as exc:
        console.print(f"[red]Answer generation failed:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print("\n[bold]Answer[/bold]")
    console.print(answer)

    if retrieval.pruned_chapters:
        console.print(f"\n[cyan]Pruned chapters:[/cyan] {', '.join(retrieval.pruned_chapters)}")

    table = Table(title="Usage")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Prompt tokens", str(usage.prompt_tokens))
    table.add_row("Completion tokens", str(usage.completion_tokens))
    table.add_row("Prompt bytes", str(usage.prompt_bytes))
    table.add_row("Estimated cost (USD)", f"{usage.estimated_cost_usd:.8f}")
    console.print(table)


@app.command()
def benchmark(
    questions_file: Path = typer.Option(Path("examples/questions.txt"), help="One question per line"),
    index_dir: Path = typer.Option(Path("data/index"), help="Saved index directory"),
    model: str = typer.Option("gpt-4o-mini", help="LLM model for pricing"),
    top_k_chunks: int = typer.Option(8, help="Chunks for both modes"),
    top_n_chapters: int = typer.Option(3, help="Chapters in pruned mode"),
) -> None:
    if not _index_ready(index_dir):
        console.print(f"[yellow]Index not found in {index_dir}.[/yellow]")
        console.print("Run: edu-tutor ingest --pdf-dir data/pdfs --index-dir data/index")
        raise typer.Exit(code=0)

    if not questions_file.exists():
        console.print(f"[red]Questions file not found:[/red] {questions_file}")
        raise typer.Exit(code=1)

    try:
        index = load_index(index_dir=index_dir)
    except (FileNotFoundError, json.JSONDecodeError, OSError, KeyError) as exc:
        console.print(f"[red]Could not load index:[/red] {exc}")
        raise typer.Exit(code=1)

    questions = [q.strip() for q in questions_file.read_text(encoding="utf-8").splitlines() if q.strip()]

    if not questions:
        console.print("[red]No questions found in questions file.[/red]")
        raise typer.Exit(code=1)

    baseline_cost = 0.0
    pruned_cost = 0.0
    baseline_tokens = 0
    pruned_tokens = 0
    baseline_bytes = 0
    pruned_bytes = 0

    for q in questions:
        b_ret = retrieve_baseline(index=index, question=q, top_k_chunks=top_k_chunks)
        b_ctx = render_context(b_ret.chunks)
        try:
            _, b_usage = generate_answer(model=model, question=q, context=b_ctx)
        except Exception as exc:
            console.print(f"[red]Benchmark failed in baseline mode:[/red] {exc}")
            raise typer.Exit(code=1)

        p_ret = retrieve_pruned(
            index=index,
            question=q,
            top_n_chapters=top_n_chapters,
            top_k_chunks=top_k_chunks,
        )
        p_ctx = render_context(p_ret.chunks)
        try:
            _, p_usage = generate_answer(model=model, question=q, context=p_ctx)
        except Exception as exc:
            console.print(f"[red]Benchmark failed in pruned mode:[/red] {exc}")
            raise typer.Exit(code=1)

        baseline_cost += b_usage.estimated_cost_usd
        pruned_cost += p_usage.estimated_cost_usd
        baseline_tokens += b_usage.prompt_tokens
        pruned_tokens += p_usage.prompt_tokens
        baseline_bytes += b_usage.prompt_bytes
        pruned_bytes += p_usage.prompt_bytes

    n = len(questions)
    savings_pct = 100.0 * (baseline_cost - pruned_cost) / baseline_cost if baseline_cost > 0 else 0.0

    table = Table(title="Baseline vs Context Pruning")
    table.add_column("Metric")
    table.add_column("Baseline", justify="right")
    table.add_column("Pruned", justify="right")

    table.add_row("Avg prompt tokens/query", f"{baseline_tokens / n:.2f}", f"{pruned_tokens / n:.2f}")
    table.add_row("Avg prompt bytes/query", f"{baseline_bytes / n:.2f}", f"{pruned_bytes / n:.2f}")
    table.add_row("Avg cost/query (USD)", f"{baseline_cost / n:.8f}", f"{pruned_cost / n:.8f}")
    table.add_row("Total cost (USD)", f"{baseline_cost:.8f}", f"{pruned_cost:.8f}")

    console.print(table)
    console.print(f"\n[bold green]Estimated savings:[/bold green] {savings_pct:.2f}%")


if __name__ == "__main__":
    app()
