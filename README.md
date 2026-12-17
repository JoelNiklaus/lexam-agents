# Comparing five agent harnesses on LEXam-hard

Giving agents access to Swiss law changed their scores more than switching harnesses. Here you can recompute the main comparisons and draw all five figures from the [numeric results](https://huggingface.co/datasets/joelniklaus/lexam-hard-agents). No model calls, GPU or legal server required.

The table shows mean judge scores out of 100 on the same 518 questions, with the exam year in the prompt. The direct call had no tools.

| Harness | No server | entscheidsuche | OpenCaseLaw |
| --- | ---: | ---: | ---: |
| OpenCode | 26.7 | 39.5 | 48.4 |
| Hermes | 27.5 | 36.6 | 48.0 |
| mini-swe-agent | 27.0 | 34.7 | 43.8 |
| DeerFlow | 26.1 | 31.6 | 44.9 |
| Mike | 24.8 | 29.8 | 39.5 |
| Direct call | 25.1 | — | — |

## Install and reproduce

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Git and curl. In a new directory:

```bash
git clone https://github.com/JoelNiklaus/lexam-hard-agents.git
cd lexam-hard-agents
uv venv --python 3.12
uv pip install -r requirements.txt
mkdir -p data
for file in dated.parquet undated.parquet october.parquet reform_tasks.txt usage.json reruns.json; do
  curl -fsSL "https://huggingface.co/datasets/joelniklaus/lexam-hard-agents/resolve/main/$file" -o "data/$file" || exit 1
done
sha256sum -c SHA256SUMS
```

From the repository root, run both commands in the same Bash session:

```bash
mkdir -p build
common="--dated data/dated.parquet --undated data/undated.parquet --reform-tasks data/reform_tasks.txt --usage data/usage.json"
.venv/bin/python scripts/blog_numbers.py $common --october-undated data/october.parquet --error-reruns data/reruns.json --json build/scores.json --markdown build/numbers.md
.venv/bin/python scripts/plot_lexam_blog.py $common --out build
```

Read `build/numbers.md` for cell scores, paired intervals, token counts, judge disagreement and the effect of replacements. `build/scores.json` contains the computed statistics. `build/` also contains `headline.png`, `tokens.png`, `tooluse.png`, `servers.png` and `date.png`. Rounding the displayed means before subtraction can change a difference by 0.1 points.

## Reproduce the jurisdiction tables

After the commands above, download the `jurisdiction` and `course` labels from the LEXam-hard revision pinned in `configs/study.yaml`. Both tables use the main dated runs (no `@oct`), including `mini` and `mini-ocl`. Only the matched comparisons of legal sources and exam-year prompts use the earlier mini-swe-agent pair. The task key is `lexam-openquestion-` plus the first 12 hex characters of SHA-256 of the UTF-8 LEXam `id`. We draw 10,000 paired bootstrap samples within each group, seed 0. Results use unrounded means. The two international courses are subsets, not additional tasks.

Read `build/jurisdiction.md` for the two tables in Appendix D.

```bash
curl -fsSL 'https://huggingface.co/datasets/joelniklaus/LEXam-hard/resolve/003e08062e24319b6d8835712b15278d6ebccbd7/data/test-00000-of-00001.parquet' -o data/lexam-hard.parquet || exit 1
printf '%s  %s\n' '548c96b5e25aa862534a70da4cc36aa071148d69681e6658d409fc2c83c014db' data/lexam-hard.parquet | sha256sum -c - || exit 1
.venv/bin/python -m scripts.jurisdiction --dated data/dated.parquet --benchmark data/lexam-hard.parquet > build/jurisdiction.md
```

## Which runs go into the table?

[Study settings](configs/study.yaml) records the model, versions and conditions. It describes the experiment, not a job launcher. In `dated.parquet`, select the harness name alone, then append `-es` or `-ocl`. `mini` stands for mini-swe-agent. The date and legal-source comparisons use the matched October mini-swe-agent rows (`@oct`), not its November reruns. Their no-server and OpenCaseLaw means are 26.7 and 42.4. See [run definitions](scripts/lexam_blog_data.py) for all pairs.

We average each question’s available grades, then average over questions and multiply by 100. We draw 10,000 bootstrap samples of questions with seed 0, using the same sample for both sides of each difference. We report the 2.5th and 97.5th percentiles.

This analysis starts from selected attempts and aggregate tool counts. It does not launch agents, regrade answers, count raw log entries or reproduce separate diagnostic runs such as the 119-question Mike follow-up. It includes no trajectories, source documents or model text.

## Limitations

These scores describe one model on deliberately difficult questions. Each setup got one attempt per question. The judge is a model, not a panel of lawyers. Task bootstrap intervals do not measure variation across repeat runs or changes to the servers. Small differences are hard to interpret across run windows.

OpenCaseLaw is a live service. Its corpus refreshes nightly. Its tool descriptions and search reranker changed during the study. Some tools use Claude. A new run can return different sources even with identical prompts. Co-author Jonas Hertner develops and operates OpenCaseLaw.

## Citation

Joel Niklaus and Jonas Hertner (2026). [The legal database matters more than the agent harness](https://huggingface.co/blog/joelniklaus/lexam-hard-agents). Cite the [LEXam-hard selection](https://huggingface.co/datasets/joelniklaus/LEXam-hard#licence-and-citation) and [Fan et al., LEXam](https://arxiv.org/abs/2505.12864) for the underlying benchmark.

```bibtex
@misc{niklaus2026lexamhardagents,
  title        = {The legal database matters more than the agent harness},
  author       = {Niklaus, Joel and Hertner, Jonas},
  year         = {2026},
  howpublished = {Hugging Face Community Blog},
  url          = {https://huggingface.co/blog/joelniklaus/lexam-hard-agents}
}
```

## Licence

The analysis code is available under the [MIT licence](LICENSE). The accompanying numeric results have a separate [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). Third-party data, models and services retain their own terms.
