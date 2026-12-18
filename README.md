# ForgeAI

ForgeAI is a CLI factory that turns a short brief and a document folder into a runnable,
tested agent definition.

## Run

```powershell
python forge.py build "I need an assistant that answers HR policy questions." ./demo_data/hr_docs --output ./demo_runs/hr
python forge.py chat ./demo_runs/hr/agent.json ./demo_data/hr_docs

python forge.py build "I need an assistant that helps staff find catalogue and supplier information." ./demo_data/procurement_docs --output ./demo_runs/procurement
python forge.py chat ./demo_runs/procurement/agent.json ./demo_data/procurement_docs --question "Which supplier provides pump seals?"
```

## Core pipeline

1. Inspect documents and create a structured requirements document.
2. Detect unsupported facts and attach only relevant tools.
3. Generate a declarative agent prompt and retrieval configuration.
4. Generate at least 20 answerable, refusal, and edge-case evaluations.
5. Score with deterministic groundedness/correctness/refusal checks.
6. Run a maximum of three targeted critic-optimizer iterations.
7. Emit requirements, agent, eval set, results, logs, scorecards, and a limitations report.

The chat runner loads any generated `agent.json` and uses local document retrieval. It
does not require API credentials or a hosted model.

## Demo generation

The synthetic demo source files and prompts are committed under `demo_data/`. The prompts
used to create those source documents are included so the demonstrations are reproducible.

## Tests

```powershell
python -m unittest discover -s tests -v
```
