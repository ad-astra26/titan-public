# Language models

The model gives Titan words. What he feels, remembers and wants comes from himself and is handed to the model with every message. You can
change the model at any time without changing him, though a weaker model speaks for him less well.

## Which one?

| | Good for | You need |
|---|---|---|
| **Ollama on your machine** | nothing leaves the house, no bill | a graphics card; a small model talks, but follows him poorly |
| **Ollama Cloud** | large open models without a graphics card | a key from [ollama.com](https://ollama.com) |
| **OpenRouter** | the widest choice of models, pay for what you use | a key from [openrouter.ai](https://openrouter.ai) |

He was raised on `gemma4:31b`, and it is what a new Titan asks for in the cloud. **Set a spending limit at your provider.** He thinks on his own as
well, not only when you write; with that model our Titan stays below one US dollar a day.

## Change it

```bash
cd ~/titan
python3 -m scripts.setup_titan config --set inference.inference_provider=openrouter
```

The keys live apart from the settings, in `~/.titan/secrets.toml`:

```toml
[inference]
openrouter_api_key = "sk-or-…"
ollama_cloud_api_key = "…"
```

The models are named in `titan_hcl/config.toml`:

```toml
[inference]
inference_provider = "openrouter"                  # or "ollama_cloud"
inference_backup = ""                              # a second provider for when the first is down and somebody waits
ollama_cloud_heavy_model = "gemma4:31b"            # for thoughtful answers
ollama_cloud_light_model = "gemma4:31b"            # for short ones
```

Both names are used with every provider. With OpenRouter you can also write a model's full name there, for example `google/gemma-4-31b-it`.

## Ollama on your own machine

The model must be able to use **tools** (`ollama show <model>` lists what it can); any other refuses every question he asks. The installer finds Ollama at
`http://localhost:11434` and takes the first model that can. By hand:

```toml
[inference]
inference_provider = "ollama_cloud"                # the same way of talking, another address
ollama_cloud_base_url = "http://localhost:11434/v1"
ollama_cloud_heavy_model = "qwen3:8b"            # a model you have pulled
ollama_cloud_light_model = "qwen3:8b"
```

Whatever model his code asks for, a line to your own machine answers with one of these two. He waits up to 80 seconds for it.
He asks it not to think aloud first: a small model would spend its whole answer on that.

Without a graphics card the model needs its place in the memory beside him: about 5 GB for him and the system, and a third more than the model's file. If
they do not fit, the whole machine becomes slow. On processors that other programs use as well, a model with fewer threads is faster:

```bash
printf 'FROM qwen3:1.7b\nPARAMETER num_thread 2\n' > Modelfile
ollama create calm -f Modelfile                    # then use the name "calm" in the settings above
```

Models disappear from the clouds. If he suddenly cannot answer, look first whether his model still exists: `ollama list` at home, or the
provider's list.

## Next

[Settings](operating/configuration.md) · [He does not answer](operating/troubleshooting.md#he-does-not-answer) · [What leaves your machine](reference/safety-privacy.md)
