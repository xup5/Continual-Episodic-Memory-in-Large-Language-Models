# Datasets

This directory contains the two datasets used in the paper, along with the code to reproduce them.

## Datasets

### `wiki_dataset.json`

1,000 Wikipedia passages about events after January 2026 (post-training cutoff for LLaMA 3.1), each with:

- `title`: article title
- `text`: original Wikipedia text
- `cleaned_text`: GPT-cleaned version (used for training)
- `qa`: list of `[question, answer]` pairs for evaluation (5,877 entries; 5,873 distinct questions)
- `qa_split`: list of `"val"` / `"test"` labels, aligned by index with `qa`
- `paraphrases`: 9 paraphrased versions of the passage (used for consolidation training)

### `character_dataset.json`

1,000 episodic memory stories for the character Elias Zhang, spanning ages 15-64 (1960-2009), each with:

- `story`: the episodic memory narrative
- `theme`: story theme
- `year`, `elias_age`: temporal context
- `qa_pairs`: QA pairs for evaluation (5,211 total), each with `question`, `answer`, and a
  `split` field of `"val"` or `"test"`
- `paraphrases`: 9 paraphrased versions

### `character_profiles/`

Contains the Elias Zhang character framework (`elias_zhang_framework.txt`) -- a detailed 50-year life timeline used as the template for story generation.

## Dataset Construction

All construction scripts are in `construction/`. They require API access (set `HARVARD_API_KEY` and/or `GEMINI_API_KEY` as environment variables).

### Wiki dataset pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `wiki_craw_2026.ipynb` | Crawl Wikipedia API for articles about post-2026 events |
| 2 | `clean_and_build_wiki_1000_long.py` | Clean articles via GPT, sample 1,000 |
| 3 | `generate_wiki_QA.py` | Generate QA pairs for each passage |
| 4 | `generate_paraphrases.py` | Generate 9 paraphrases per passage |
| 5 | `filter_datasets.py` | Remove stale and iRAG-N=1-fail QA pairs |

### Character dataset pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `generate_elias_stories_from_framework.py` | Generate 1,000 episodic stories from the Elias Zhang framework |
| 2 | `generate_paraphrases.py` | Generate 9 paraphrases per story |
| 3 | `filter_datasets.py` | Remove stale and iRAG-N=1-fail QA pairs |

### Extending with more characters (optional)

The paper uses a single character (Elias Zhang). To generate additional characters:

1. Run `generate_character_frameworks.py` to create new character life frameworks using the Elias template
2. Adapt `generate_elias_stories_from_framework.py` for the new character
3. Follow steps 2-3 of the character pipeline above

This is provided for extensibility and is not required to reproduce the paper's results.

### Shared utilities

- `config.py` -- API configuration (base URL, model, API key from environment)
