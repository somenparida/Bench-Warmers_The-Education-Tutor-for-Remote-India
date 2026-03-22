from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .ingest import load_index
from .llm import generate_answer
from .retrieval import render_context, retrieve_baseline, retrieve_pruned


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")

    index_dir = Path(os.getenv("INDEX_DIR", "data/index"))

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/api/ask")
    def ask():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        mode = (payload.get("mode") or "pruned").strip().lower()
        model = (payload.get("model") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")).strip()

        try:
            top_k_chunks = int(payload.get("top_k_chunks", 8))
            top_n_chapters = int(payload.get("top_n_chapters", 3))
        except (TypeError, ValueError):
            return jsonify({"error": "top_k_chunks and top_n_chapters must be integers"}), 400

        if not question:
            return jsonify({"error": "question is required"}), 400

        if not index_dir.exists():
            return jsonify({"error": f"Index not found at {index_dir}. Run ingest first."}), 400

        try:
            index = load_index(index_dir=index_dir)
        except Exception as exc:
            return jsonify({"error": f"Could not load index: {exc}"}), 400

        if mode == "baseline":
            retrieval = retrieve_baseline(index=index, question=question, top_k_chunks=top_k_chunks)
        elif mode == "pruned":
            retrieval = retrieve_pruned(
                index=index,
                question=question,
                top_n_chapters=top_n_chapters,
                top_k_chunks=top_k_chunks,
            )
        else:
            return jsonify({"error": "mode must be either 'baseline' or 'pruned'"}), 400

        context = render_context(retrieval.chunks)
        try:
            answer, usage = generate_answer(model=model, question=question, context=context)
        except Exception as exc:
            return jsonify({"error": f"Answer generation failed: {exc}"}), 502

        return jsonify(
            {
                "answer": answer,
                "mode": mode,
                "model": model,
                "pruned_chapters": retrieval.pruned_chapters,
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "prompt_bytes": usage.prompt_bytes,
                    "estimated_cost_usd": usage.estimated_cost_usd,
                },
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
