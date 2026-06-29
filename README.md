# Agent Memory and Long-Horizon Consistency in Agentic AI

A **survey + taxonomy + benchmark + experimental evaluation** of agent memory and long-horizon consistency in foundation-model agents.

- 📄 **Paper** — preprint (LaTeX in [`paper-latex/`](paper-latex/))
- 💾 **Dataset** — [Hugging Face: HieuNguyenDang/long-horizon-agent-memory](https://huggingface.co/datasets/HieuNguyenDang/long-horizon-agent-memory)
- 💻 **Code** — this repository

## What's here

This project studies how foundation-model agents store, update, and use memory over long, multi-session interactions. It contributes:

1. **A three-lens memory taxonomy** — organising agent memory along *forms* (token-level / parametric / latent), *functions* (factual / experiential / working), and *dynamics* (formation / evolution / retrieval).
2. **A long-horizon failure taxonomy** — three root causes (memory degradation, planning instability, execution fragility) surfacing as four manifested modes (stalling, regression, cascading failure, attention dilution), reframing long-horizon failure as a *trajectory-stability* problem.
3. **A benchmark gap analysis** — ten representative benchmarks across seven dimensions, yielding five concrete evaluation gaps.
4. **A memory-centric benchmark** — test cases as *event streams* with stage-level probes, bilingual (Vietnamese/English), multimodal, with a built-in failure-mode taxonomy.
5. **An evaluation harness** — comparing four memory strategies (no-memory, retrieval, summarisation, structured update) across four foundation models under one protocol.

## The benchmark

Each case is a long **event stream** overlaid with sparse **stages** — probe points whose correct answer depends on information introduced arbitrarily earlier. Scoring is resolved step → stage → trajectory, and every stage is annotated with the failure mode it would exhibit if answered wrongly.

The current release: **40 cases** (15 AMA-Bench · 15 LongMemEval · 10 LoCoMo), **288 stages**, ≈ **1,400 events**, bilingual VN/EN with image-bearing cases. Licensing is mixed (MIT / CC BY-NC) and recorded per case. The cases and image assets are distributed via the [Hugging Face dataset](https://huggingface.co/datasets/HieuNguyenDang/long-horizon-agent-memory), not committed here.

## Repository structure

```
.
├── experiment/        # evaluation harness (4 strategies × 4 models) — see experiment/README.md
├── benchmark/         # benchmark schema & structure (cases/assets live on Hugging Face)
├── paper-latex/       # the preprint (arXiv-style LaTeX); paper.pdf is a built preview
├── datn/              # graduation thesis (LaTeX, content in English)
├── datn-vi/           # graduation thesis (LaTeX, Vietnamese)
├── requirements.txt   # Python dependencies
└── .env.example       # API-key template
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in your API keys
python experiment/run.py    # run the full evaluation matrix
```

See [`experiment/README.md`](experiment/README.md) for the harness architecture, configuration, and the full set of commands. The benchmark cases must be obtained from the Hugging Face dataset first.

## Reproducibility

The harness is multi-threaded with per-provider rate limiting and trajectory-level checkpoint/resume; each run persists the raw model answer so scores can be recomputed offline without re-querying any model. Optional [Langfuse](https://langfuse.com) tracing records every model call. Each cell is run once; agreement across the four backbones serves as a robustness signal in place of formal error bars.

## License

- **Code** (this repository): MIT.
- **Dataset**: mixed, recorded per case — MIT (AMA-Bench, LongMemEval) and CC BY-NC 4.0 (LoCoMo-derived cases). The dataset as a whole is released under the most restrictive of its components (non-commercial).

## Citation

If you use this benchmark or harness, please cite the accompanying paper:

```bibtex
@misc{nguyen2026agentmemory,
  title  = {Agent Memory and Long-Horizon Consistency in Agentic AI:
            A Survey, Benchmark Design Proposal, and Experimental Evaluation},
  author = {Nguyen Dang, Hieu and Nguyen, Tuan Dung},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/hnguyen04/long-horizon-benchmark-design}
}
```
