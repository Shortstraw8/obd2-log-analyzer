# OBD-II Log Analyzer with a Local AI Model

Reads a vehicle data log, works out what looks wrong, and lets you ask about the
results in plain English. Everything runs on my own server. No cloud AI is used.

**Python does the math. The model only explains it.** Early on, the model
"verified" the engine as 237.0 cubic inches when it is 238.0, so it is never
trusted with calculations.

## How it works

1. `analyze.py` reads a CSV exported from the BlueDriver phone app.
2. Python calculates fuel trims, coolant temperatures, top speed and distance.
3. Fixed rules flag problems and list what to check first.
4. The model gets that short report and `notes/<vehicle>.md`, never the raw log.
5. Python checks each answer for numbers that are not in the report or notes.

The analyzer only reads files. It never connects to a vehicle, and the model
cannot run commands.

## Usage

Needs Python 3 and nothing else to install. `--explain`, `--chat` and
`evaluate.py` also need Ollama.

```bash
python3 analyze.py drive.csv --vehicle dakota            # report only
python3 analyze.py drive.csv --vehicle dakota --explain  # add an explanation
python3 analyze.py drive.csv --vehicle dakota --chat     # ask questions
python3 -m unittest test_analyze                         # run the tests
python3 evaluate.py drive.csv --label baseline           # score the model
```

## Files

| File | Purpose |
|---|---|
| `analyze.py` | The analyzer |
| `test_analyze.py` | Tests, using made-up drives |
| `evaluate.py` | Scores the model on fixed questions |
| `bench.py` | CPU vs GPU speed test |
| `notes/dakota.md` | Background the model reads about the truck |
| `obd_log.py` | Optional read-only logger for a USB adapter (needs `pip install obd`). Not yet tried on a vehicle. |

## Setup

- Debian 13, Ryzen 7 5700G, 32 GB RAM, Radeon RX 6600 XT (8 GB)
- Ollama 0.40.25 on the Vulkan backend, listening on 127.0.0.1 only
- Model: `gemma4:e4b-it-qat`

## Results

`evaluate.py` asks 10 fixed questions, 3 times each. Three are traps, where the
right answer is "that is not in this report".

| Settings | Score | Speed | Per answer | On GPU | Memory |
|---|---|---|---|---|---|
| Baseline: 4,096 context, temperature 0, thinking off | 30/30 | 66.9 tokens/s | 0.3 s | 100% | 3.0 GB |

Answers are scored by keywords, and repeat runs at temperature 0 are nearly
identical, so this is closer to 10 separate checks than 30.

## Incident: model crashed on long prompts

- **Symptom:** "500 Internal Server Error: unexpected EOF" on the second message
- **Evidence:** the Ollama log showed `free(): invalid pointer` while processing
  a 1,468-token prompt. A 40-token prompt had worked.
- **Ruled out:** running out of memory, a GPU reset, the integrated GPU
- **Reproduced:** one command with a prompt of about 1,500 words, on Mesa 25.0.7
- **Fix:** upgraded Mesa to 26.1.6 from trixie-backports
- **Verified:** the same test passed 3 out of 3 times
- **Likely cause:** a bug in the older AMD Vulkan driver (not confirmed upstream)

## Limits

- The thresholds at the top of `analyze.py` are rules of thumb, not factory specs.
- It points to what to test first. It does not replace a proper diagnosis.
- Logs are not included, because BlueDriver puts the VIN in the file name.

## Credits

Built with help from an local AI assistant. I ran it, working to test it on my own vehicles, and
traced and fixed the driver crash on my server.
