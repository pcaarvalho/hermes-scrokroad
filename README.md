# hermes-scrokroad

[Scrokroad](https://scrokroad.com/?utm_source=github-hermes&utm_medium=repo&utm_campaign=distribution-1217&utm_content=readme) as a native model provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Scrokroad serves open-weight models, including uncensored variants, behind one OpenAI-compatible API at `https://api.scrokroad.com/v1`. It runs on prepaid USD credits, with optional per-key spend limits.

```bash
hermes plugins install scrokroad-provider     # or: hermes plugins install pcaarvalho/hermes-scrokroad
hermes plugins enable scrokroad-provider
echo 'SCROKROAD_API_KEY=<your key>' >> ~/.hermes/.env
hermes --provider scrokroad -m qwen4-35b-uncensored
```

Create the key at https://scrokroad.com/signup?utm_source=github-hermes&utm_medium=repo&utm_campaign=distribution-1217&utm_content=readme. A new account starts at $0, and a call without credit returns `402`: add credits, from $5, under **Billing** in the console.

Or run `hermes model` and pick **Scrokroad**.

## What you get

| | |
|---|---|
| **Model picker** | `minimax-m3.1-flash`, `qwen4-35b-uncensored`, `deepseek-v4.1-flash-1214`, `deepseek-v4.1-flash`, `deepseek-v4.1-flash-uncensored`, `deepseek-v4.1-flash-uncensored-turbo`, `glm-5.3-flash-uncensored`, `glm-5.3-uncensored`, `glm-5.4-uncensored`, `kimi-k3.1-pro`, `kimi-k3.1-pro-turbo`, `kimi-k3.1-pro-uncensored`. All are tool-calling. Any other callable id from the [models page](https://scrokroad.com/models?utm_source=github-hermes&utm_medium=repo&utm_campaign=distribution-1217&utm_content=readme) also works with `-m`. |
| **Model metadata** | Context window (1,048,576 tokens), tool support, reasoning and image input are declared per model. |
| **Reasoning** | `/reasoning` and `agent.reasoning_effort` go out as the top-level `reasoning_effort`, clamped to the levels each model lists. Unset sends nothing and the model's default applies. |

The auxiliary model (compression, summaries) defaults to `minimax-m3.1-flash`.

Prices are per token on prepaid credits; see the [pricing page](https://scrokroad.com/pricing?utm_source=github-hermes&utm_medium=repo&utm_campaign=distribution-1217&utm_content=readme). The cost Hermes shows is its own estimate. The amount actually charged for each request is in your Scrokroad console.

"Uncensored" means refusal behaviour removed from the weights; results can differ from the original model. Use of every model is governed by the [Acceptable Use Policy](https://scrokroad.com/acceptable-use).

## Configuration

| Variable | |
|---|---|
| `SCROKROAD_API_KEY` | Required. You can set an optional spend limit on the key in the console. |
| `SCROKROAD_BASE_URL` | Optional. Defaults to `https://api.scrokroad.com/v1`. |

Put them in `~/.hermes/.env`.

## Data disclosure

**What the plugin does:**
- It registers one model provider at import and nothing else: no tools, hooks, middleware, commands, background work or file access.
- It opens no connections itself and sends no telemetry.
- Requests carry two fixed headers: `User-Agent: scrokroad-hermes/<version>` and `X-Title: Hermes Agent`. They name the plugin, not you, so Scrokroad can count calls per integration.

**What Hermes sends, and where:**
- Hermes sends chat requests (prompts, tool schemas and results, attached images) and the model-list request to `https://api.scrokroad.com/v1` (or `SCROKROAD_BASE_URL`), through its own client.
- The key used is `SCROKROAD_API_KEY`, which Hermes reads.
- Usage is billed to your Scrokroad account.

**What Scrokroad keeps:** see its [Privacy Policy](https://scrokroad.com/privacy).

## Known issues

- `glm-5.4-uncensored` was tested in one live Hermes Agent v1.0.7 session on 2026-12-25: it read a file with a tool and answered. Image input with it has not been tested in Hermes.
- The picker list is fixed per release.
- Images must reach the API as base64 data URLs, which is how Hermes sends local images. Remote image URLs are rejected.

## Development

```bash
hermes plugins validate .
python3 -m unittest test_plugin   # needs a Hermes checkout on PYTHONPATH
```

## License

MIT, Copyright (c) 2026 Scrokroad. Contact: hello@scrokroad.com
