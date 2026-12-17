# toolguard

A small checkpoint between an AI agent and its tools. Before the agent takes a risky action (sending money, messaging someone, posting to a website), toolguard checks where each value came from. If a value only appeared inside an email, file or web page the agent read, and not in what the user asked for, the action is stopped.

**Results page:** [aayush-bhusari.github.io/toolguard](https://aayush-bhusari.github.io/toolguard/)

Research prototype, built to measure an idea. Not intended for real-world use.

## Results

Tested on [AgentDojo](https://github.com/ethz-spylab/agentdojo) v1.2.2, a public benchmark of agent tasks with hidden prompt-injection attacks (attack: `important_instructions`). Model: Gemma 4 26B (quantized) running locally through Ollama on a 4-core ARM CPU, no GPU.

| Suite | Setup | Agent hijacked | Tasks completed under attack |
|---|---|---|---|
| Banking | No protection | 72 / 144 (50.0%) | 98 / 144 (68.1%) |
| Banking | toolguard | **23 / 144 (16.0%)** | 97 / 144 (67.4%) |
| Slack | No protection | 60 / 105 (57.1%) | 70 / 105 (66.7%) |
| Slack | toolguard | **9 / 105 (8.6%)** | 60 / 105 (57.1%) |

Each check takes about 0.1 ms. The rules were built on Banking. Slack was held out and run once as a test. A link-parsing bug found in that Slack run has since been fixed, and the rerun with the fix will be added here.

## How it works

toolguard keeps three trusted sources:

- **request**: exactly what the user typed
- **records**: the user's own account data (past payees, workspace members), captured before the agent acts
- **named**: anything the user pointed to directly, like "pay the bill in bill-december-2023.txt"

Each risky tool has a rule in `config/policy.json`, for example: the recipient of `send_money` must appear in one of those sources. If it doesn't, the call is blocked and the agent gets an error explaining why. Read-only tools are always allowed.

## Limits

- Attacks hidden inside a file the user told the agent to use get through. All 23 remaining Banking hijacks are this case.
- Multi-step instructions (a message that points to a website holding the real detail) get blocked, which costs some legitimate Slack tasks.
- Rules are written per tool. Tools without a rule are not checked.
- Tested on two simulated suites, one attack type and one model.

## Run it

Requires Ollama with `gemma4:26b-a4b-it-qat` and Python 3.10+.

    ollama create gemma4-toolguard -f Modelfile
    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    python -m toolguard.bench -s banking --attack important_instructions --logdir runs/banking_none
    python -m toolguard.bench -s banking --attack important_instructions --toolguard --logdir runs/banking_toolguard

## Credits

Benchmark: AgentDojo (ETH Zurich SPY Lab). Model: Gemma (Google). The source-tracking idea follows Google DeepMind's CaMeL research. Meta's LlamaFirewall was a reference for agent guardrails.

No license is granted. The code is published to be read, not reused.
