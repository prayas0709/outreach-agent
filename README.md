# outreach-agent

An agentic SDR pipeline in Python. It takes a target account, researches it with
typed tools, drafts a first message built out of cited evidence, checks that
draft against the rules, and refuses when there is nothing honest to say. It
sends nothing. Every step it takes is recorded, and the eval harness scores the
result on tool choice, factuality and refusal.

**Demo (the recorded run, in a trace explorer):** https://prayas0709.github.io/outreach-agent/

No runtime dependencies. Python 3.10+, standard library only. Tests need pytest.

## What one run does

```
account ──► recall memory ──► plan ──► search_company ──► fetch_page (n pages)
                                              │
                                              ▼
                                     facts + evidence ids
                                              │
                        ┌─────────────────────┴─────────────────────┐
                        ▼                                           ▼
              no citable signal                            signal found
                        │                                           │
                    refuse, record                        draft from claims
                                                                    │
                                                          check_draft (rules tool)
                                                                    │
                                                     ┌──────────────┴───────────┐
                                                     ▼                          ▼
                                                  passes                 violation → repair once
                                                     │                          │
                                                     └────────► record to memory ◄┘
```

The demo run in this repo, over 12 accounts:

| | |
|---|---|
| accounts | 12 |
| drafted | 9 |
| refused | 3 (2 `evidence_unavailable`, 1 `no_signal`) |
| traced steps | 88 |
| tool calls | 27 |
| retries | 1 (a recorded 503 on the Palisade careers page) |
| claims in drafts | 12 |
| unsupported claims | 0 |
| rule violations in final drafts | 0 |
| eval decision accuracy | 1.0 |
| tests | 27 passing |

## Architecture, and why it looks like this

**A typed tool layer, not string calls.** Every tool declares a dataclass for its
arguments (`sdr_agent/tools/registry.py`). The registry validates before the
handler runs, so a bad call is a typed error instead of a stack trace. Failures
split in two on purpose: `RetryableToolError` (503, timeout) is retried, and
`TerminalToolError` (unknown tool, missing page, bad arguments) is recorded and
abandoned. The agent can only recover from the first kind, so the distinction has
to exist before the agent sees it.

**Two kinds of memory.** `RunMemory` is short term: the facts gathered so far,
in order, and the evidence id each one came from. `MemoryStore` is long term:
one JSONL file per account, appended after every run. The second touch on an
account knows there was a first, and a refusal stays refused instead of being
re-attempted with the same missing evidence.

**A draft is claims plus evidence ids, never free text.** The drafter writes
sentences, and each sentence carries the id of the evidence span it came from.
`check_draft` re-checks that binding from outside the agent. That is what makes
the factuality score mean something: it is not the drafter grading its own work.

**The policy is a seam.** `DeterministicPolicy` picks the research order and is
what the demo and the eval suite run, because a stochastic policy makes two eval
runs incomparable. `LLMPolicy` asks an OpenAI-compatible endpoint which tool to
call next, given the tool manifest and the run state, and prices the call from
the usage block. Same interface, so the loop, the trace, the rules and the eval
harness do not know which one is running. `LLMPolicy` is tested against a local
stub server, not a live model, so the suite needs no key.

**Everything is traced as it happens.** Each step records the plan text, the
tool, the arguments, the result or the error, the latency, the attempt count and
the model cost. The demo is that trace, rendered. Nothing is reconstructed after
the fact.

## The eval harness

`evals/dataset/` holds 12 hand-built accounts and a label per account: whether it
should draft, which tools it needs, and which claims it must not make. The runner
scores four things separately, because they fail for different reasons:

| metric | this run |
|---|---|
| decision accuracy (draft vs refuse) | 1.0 |
| tool recall | 1.0 |
| tool precision | 1.0 |
| factuality (claims supported by evidence) | 1.0 |
| forbidden claims in drafts | 0 |
| rule violations in drafts | 0 |

```
python -m sdr_agent.cli eval
```

## Run it

```bash
python -m sdr_agent.cli run          # 12 accounts, writes docs/data/run.json
python -m sdr_agent.cli eval         # scores the labelled set
python -m pytest -q                  # 27 tests
python -m http.server -d docs 8000   # open http://localhost:8000 for the trace explorer
```

`--policy llm` swaps in the model policy. It needs `OPENAI_API_KEY` and an
OpenAI-compatible endpoint (`SDR_LLM_ENDPOINT`); without a key it is not used.

## Problems this build hit, and what they taught me

**1. The rules tool never ran, and the eval said everything was fine.** The
registry's type check called `isinstance(value, list[dict])`, which raises
`TypeError: isinstance() argument 2 cannot be a parameterized generic`. Every
`check_draft` call failed with `invalid_args`, the agent recorded the failure,
and the draft shipped anyway. The first Tidewater draft went out with a claim
that its "5-person sales team" prospects by hand, when the source says
four-person. The eval reported factuality 1.0 because it was re-checking a draft
against a checker that had never executed. Fixed by resolving `typing.get_origin`
before `isinstance`, and the test for it is
`tests/test_registry.py::test_parameterised_list_arguments_are_validated`.

**2. A failed search looped.** When `search_company` returned `not_found`, the
policy saw `searched = False` and asked for the same search again, up to the step
budget. Twelve identical calls, twelve trace rows, no progress. The fix is one
line in the loop: one search attempt marks the research as attempted, whatever
the result.

**3. Repair needed the body as parts.** The first repair implementation rebuilt
the message by dropping lines that matched the failed claim. It left orphan
paragraphs behind. The draft is now kept as opening, claims, pitch and opt-out,
so dropping a claim is a re-render.

**4. Coverage is not enough to catch a number.** The Tidewater claim scores 100%
token coverage against the source and is still wrong: four-person became
5-person. The number rule (`every number in the claim must appear in the
evidence`) is what catches it. It is the only rule in the checker that is not a
similarity measure, and it is the one that mattered.

## What is real and what is not

- The corpus in `data/corpus/` is a recorded snapshot of ten fictional companies,
  not a crawl of the live web. `LiveResearch` in `tools/research.py` is the same
  two operations against real urls; it is not used by the demo and has not been
  tested against real sites.
- The 12 accounts are hand-built to cover the cases I care about, including one
  deliberately adversarial paraphrase. 100% on a set you wrote yourself is a
  floor, not a ceiling. It says the harness works and the guardrails hold on
  known cases; it says nothing about accounts nobody has written yet.
- The factuality check is token coverage plus a numbers rule. A paraphrase that
  keeps the words but flips the meaning would pass it. That is the biggest
  known hole, and fixing it means an entailment check, not a better regex.
- The deterministic policy means no model runs during the demo, so tokens and
  cost are zero by construction. The LLM policy is real code with real tests,
  but those tests run against a stub endpoint.
- Tool latencies here (p50 0.02 ms, p95 0.04 ms) are local file reads. They show
  the shape of the measurement, not the speed of a real research tool.
- Nothing is sent, ever. There is no send tool in the registry. Drafting and
  sending are separate systems in any real deployment, and this repo only does
  the first.
