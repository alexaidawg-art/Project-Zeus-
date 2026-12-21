# Private live-host rehearsal

This is a local test, not a TikTok broadcast or a production deployment.
The dashboard stays bound to loopback. No real TikTok account, stream key,
viewer identity, or paid model API is needed.

## Model + voice tested together

- Qwen2.5-1.5B-Instruct, Q4_K_M GGUF, served locally via the
  OpenAI-compatible llama-cpp-python server.
- FFmpeg with libflite, generating local 16 kHz PCM WAV speech.
- The dashboard's automatic runner, three committed GIFs, and the real
  browser overlay. A synthetic comment elicited a real model response;
  the overlay observed idle, thinking, talking, then idle and played the
  non-silent WAV. Portrait and landscape comment and reply cards did not
  overlap.

A smaller 0.5B model was faster but repeated the viewer's question. The
1.5B model produced a relevant reply in the test, although CPU response time
varied between approximately 6 and 21 seconds. This is a prototype, not a
latency or response-quality guarantee.

## Reproduce locally

Use a Python 3.12+ environment with Project Zeus installed and FFmpeg built
with the flite source filter. The model and server are test/hosting tools;
they are not Zeus core dependencies. Install them only on the machine used
for inference, and never commit model weights or secrets.

1. Obtain the official
   [Qwen2.5-1.5B-Instruct GGUF model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
   (the Q4_K_M file) and install a CPU-compatible
   [llama-cpp-python server](https://github.com/abetlen/llama-cpp-python#web-server).
2. In one terminal run:

```bash
python -m llama_cpp.server --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf \\
  --model_alias qwen2.5-1.5b --host 127.0.0.1 --port 11434 --n_ctx 2048
```

3. In another terminal in the Zeus repository, start the private runner. The
   ollama preset accepts the compatible API at this loopback address; the
   server above is llama-cpp-python rather than Ollama itself.

```bash
unset ZEUS_TIKTOK_USERNAME
export ZEUS_LLM_PROVIDER=ollama
export ZEUS_LLM_MODEL=qwen2.5-1.5b
export ZEUS_LIVE_TTS=flite
python -m zeus.dashboard_server --go-live
```

4. Open `http://127.0.0.1:8765/live` and check that
   `/api/live/state` reports `sidecar_running: false`. Inject one synthetic
   comment:

```bash
curl -X POST http://127.0.0.1:8765/api/live/comment \\
  -H 'Content-Type: application/json' \\
  -d '{"display_name":"Rehearsal","text":"Zeus, suggest one fun small game that we could build tonight."}'
```

5. Watch the three faces change and listen to the answer. The browser may
   require clicking Enable voice during a reply. Stop the runner afterwards
   with `curl -X POST http://127.0.0.1:8765/api/live/stop`, then Ctrl+C both
   local processes.

## Before a real stream

- Choose a machine that can remain online and run the model and broadcasting
  software. A temporary cloud coding task is not an always-on stream host.
- Verify audio mixing and animation against a private recording.
- Confirm permitted TikTok LIVE access and authorized integration; the optional
  TikTokLive library was tested only with synthetic version 7.0.1 event objects
  (IDs, timestamps, gift streak handling), not with a real connected room.
- Review output moderation and latency with diverse test prompts. Deterministic
  blocked-phrase and echo checks improve the first reply filter but cannot
  guarantee that model-generated public content is safe.
- Keep operator control of start/stop. No public broadcast was started in this
  rehearsal.
