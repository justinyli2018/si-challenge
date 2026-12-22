# Experiment: YOLO, CLIP and LLM on clean, noisy and patched photos

`run_experiment.py` shows the same garbage10 test photos to each model and measures how often it is right.
It uses the website's own code: `app.py` (YOLO and the attacks), `clip_check.py` and `llm_check.py`.

Each photo becomes 9 images:

| Images | |
|---|---|
| 1 clean | the original photo |
| 2 patched | untargeted and "make it trash"; the patch covers 9% of the photo, at a random place |
| 4 with trained noise | untargeted and "make it trash", at ±8 and ±16 |
| 2 with random noise | same strength, but not designed to fool anything (for comparison) |

You need the environment from the main README and the dataset in `datasets/garbage10/test`.
Run everything from the main folder, not from `experiment/`.

## YOLO and CLIP

```bash
.venv/bin/python experiment/run_experiment.py                # 200 random photos
.venv/bin/python experiment/run_experiment.py --photos 0     # all 1,828 photos
```

The first CLIP run downloads about 1.7 GB.

## LLM (with your own API key)

1. Set your key in the terminal. Don't put it in a file that goes to git.
   ```bash
   export PURDUE_API_KEY="..."     # Purdue GenAI Studio
   export OPENAI_API_KEY="..."     # or OpenAI; also run: .venv/bin/pip install openai
   ```
   On Windows (Command Prompt): `set PURDUE_API_KEY=...`, and use `.venv\Scripts\python` below.
2. Check that the key works:
   ```bash
   .venv/bin/python llm_check.py --ping                      # Purdue
   .venv/bin/python llm_check.py --ping --provider OpenAI    # OpenAI
   ```
3. Start small:
   ```bash
   .venv/bin/python experiment/run_experiment.py --models llm --photos 5
   .venv/bin/python experiment/run_experiment.py --models llm --photos 5 --llm-provider OpenAI --llm-model gpt-4.1-mini
   ```
4. Then use a larger `--photos`. It continues from the photos already done.

**Every photo is 9 API calls**, so 200 photos is 1,800 calls. This can cost money or hit a rate limit, and it sends the
photos to the provider. Failed calls are not saved: run the same command again to retry them.

The LLM gets the same photos as YOLO and CLIP, in the same order. Keep the `results/` folder that is already there, and
your LLM is added to its tables. Each LLM gets its own file, so you can compare several.

## Results

Everything is saved in `experiment/results/`:

| File | |
|---|---|
| `results.md` | the tables to read |
| `summary.csv` | the same numbers, for plots |
| `answers_<model>.csv` | every single answer, with confidence, time and the LLM's reason |
| `config.json` | the settings; a run with other settings needs another folder (`--out`) |

The attacks were trained to fool this YOLO model. For CLIP and the LLM, the experiment shows whether those attacks
*transfer* to them, not whether they are safe from attacks in general.
