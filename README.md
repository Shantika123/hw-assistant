# Linux Hardware Q&A Assistant

A chatbot that runs on a Linux laptop and answers questions about **that machine's hardware**
in plain language: "How much RAM do I have?", "Is my SSD NVMe?", "Can I add more RAM, and how much?",
"and what about the GPU?".

The LLM **never guesses**. It can only call a small set of read-only, allow-listed tools.
The tools run system utilities safely, parse their output into JSON, and the LLM answers
from that JSON only. If data is missing, the tool says *why*, and the assistant says "I can't tell".

Example session (run with `--simulate --debug`; exact wording varies by model):

```
You: Can I add more RAM, and how much?
  [tool] get_memory_info()
Assistant: You have 16 GB of DDR4-3200 in 1 of 2 slots. The board reports a maximum of 64 GB,
so you can add up to 48 GB more (about 32 GB per slot). The maximum comes from the firmware,
so it's worth confirming on the manufacturer's spec sheet.

You: and what about the GPU?
  [tool] get_gpu_info()
Assistant: You have Intel Iris Xe integrated graphics plus an NVIDIA GeForce RTX 2050 with 4 GB VRAM.
```

---

## 1. Quick start

```bash
# Python 3.10+ on Linux (Ubuntu / Debian / Fedora / Arch / WSL)
sudo apt install pciutils dmidecode      # lspci + dmidecode (Fedora: dnf, Arch: pacman)
pip install -r requirements.txt

# Option A: no LLM at all (rule-based, works offline, no key needed)
python3 -m hwqa --offline

# Option B: Gemini (free API key from https://aistudio.google.com/apikey)
export GEMINI_API_KEY="your-key"
python3 -m hwqa

# Option C: fully local model, nothing leaves the laptop
#   install Ollama (https://ollama.com), then:  ollama pull qwen2.5:7b
python3 -m hwqa --provider ollama

# Optional: allow reading RAM slot info without running the app as root
sudo ./deploy/install-sudoers.sh
```

### Web demo

```bash
streamlit run app.py
```
The web page has the same assistant with a chat box, a "Show tool calls" panel, and a switch between
**Sample laptop** and **This server's real hardware**. It is published on Streamlit Community Cloud
(`packages.txt` installs `pciutils` and `dmidecode` there; the Gemini key is stored in the app's Secrets).
The cloud server runs as a normal user inside a VM, so its real-hardware answers also show the
"I can't tell, root needed / VM hides slots" behaviour.

Useful flags: `--debug` shows each tool call and its JSON, `--simulate` answers as if running on
a sample laptop (handy inside WSL/VMs, which hide RAM slots and GPUs), `-q "question"` asks once
and exits. In the chat: `/tools`, `/raw get_memory_info`, `/debug`, `/clear`, `/exit`.

Run the tests: `python3 -m pytest -q` (28 tests: parsers, safety, offline mode, LLM loop).

---

## 2. Architecture

```
 User question
      │
      ▼
 ┌──────────────┐   tool schemas    ┌───────────────────────────┐
 │  Agent (LLM) │ ────────────────▶ │  ToolRunner  (tools.py)   │
 │  agent.py    │ ◀──── JSON ────── │  - only registered tools  │
 └──────────────┘                   │  - strict arg validation  │
      │ answer from JSON only       │  - per-session cache      │
      ▼                             └────────────┬──────────────┘
 Chat CLI (__main__.py)                          │ command *keys*, not strings
                                                 ▼
                                    ┌───────────────────────────┐
                                    │  executor.py              │
                                    │  - fixed argv allow-list  │
                                    │  - shell=False, LC_ALL=C  │
                                    │  - trusted /usr/bin only  │
                                    │  - timeout, output cap    │
                                    │  - sudo -n for root cmds  │
                                    │  - file reads: /proc /sys │
                                    └────────────┬──────────────┘
                                                 ▼
                         lscpu · free · lsblk · lspci · nvidia-smi · dmidecode · /proc · /sys
                                                 │ raw text
                                                 ▼
                                    parsers.py → normalised JSON (bytes + "16 GB")
```

| File | Role |
|---|---|
| `hwqa/executor.py` | The only code that touches the OS. Allow-list, safe execution, permission handling. |
| `hwqa/parsers.py` | Pure functions: raw text → dicts. Unit-tested with saved real-world outputs. |
| `hwqa/tools.py` | 8 tools the LLM can call, their JSON schemas, validation, cache, fallbacks. |
| `hwqa/agent.py` | Tool-calling loop for any OpenAI-compatible LLM (Gemini, Ollama, Groq, OpenAI). |
| `hwqa/offline.py` | Rule-based mode: keyword router + templates. No LLM needed. |
| `deploy/install-sudoers.sh` | Installs a one-command, password-free sudo rule for `dmidecode -t memory`. |

### Tools exposed to the LLM

| Tool | Sources | Arguments |
|---|---|---|
| `get_cpu_info` | `lscpu` → fallback `/proc/cpuinfo` | none |
| `get_memory_info` | `free -b`, `/proc/meminfo`, `dmidecode -t memory` | none |
| `get_storage_info` | `lsblk -J -b`, `/sys/block/*/queue/rotational` | `device` (regex-validated) |
| `get_gpu_info` | `lspci -mm`, `nvidia-smi`, `/sys/class/drm` (AMD VRAM) | none |
| `get_pci_devices` | `lspci -mm` | `category` (enum) |
| `get_system_info` | `/sys/class/dmi/id`, `/etc/os-release`, `uname` | none |
| `get_battery_info` | `/sys/class/power_supply/BAT*` | none |
| `get_network_interfaces` | `/sys/class/net` | none |

Tools do the maths themselves (e.g. `can_add_up_to`, `estimated_max_per_slot`), so the LLM
only has to *phrase* the answer, not calculate.

---

## 3. Design decisions (the "things to think about")

### Safety: read-only, allow-listed, no shell
* The LLM chooses a **tool name**; it never writes a command. Unknown tools are rejected.
* Each tool maps to a **fixed argv** (`["lsblk", "-J", "-b", "-o", ...]`), run with `shell=False`,
  so `;`, `&&`, `|`, `$( )` are just characters, never executed.
* Arguments are validated strictly: unknown keys rejected, enums enforced, disk names must match
  `^[a-z][a-z0-9]{1,15}$`. `"sda; rm -rf /"` is refused before anything runs.
* Binaries are resolved **only from `/usr/bin`, `/usr/sbin`, `/bin`, `/sbin`**, so a fake `lscpu` placed
  earlier in `$PATH` is ignored. A clean environment is used (`PATH` fixed, `LC_ALL=C`).
* Every command has a 5 s timeout, no stdin and an output size cap.
* File reads are limited to `/proc`, `/sys` and `os-release` (symlinks resolved before checking).
* All commands on the list are read-only. `tests/test_safety.py` covers these cases.

### Permissions: `dmidecode` needs root
Running the whole assistant (and the LLM client) as root would be dangerous. Options considered:

| Option | Verdict |
|---|---|
| Run everything as root | Rejected: a bug or prompt injection would have root. |
| **Scoped sudo rule** for one exact command (`dmidecode -t memory`) | **Chosen.** Standard Linux, auditable, one file, easy to remove. |
| Small root helper daemon over a Unix socket / polkit | Best for a packaged desktop app; more to install. Future work. |
| Unprivileged only (`/proc`, `/sys`) | Always used as the fallback. |

The app calls `sudo -n` (non-interactive): if no rule exists, it fails instantly instead of hanging
on a password prompt, and the tool reports *"root permission is needed…"* plus the fix. The assistant
still answers what it can (total RAM from `/proc/meminfo`) and clearly says what it can't (slots, max).
The sudoers rule includes the arguments, so `sudo dmidecode -t bios` or anything else is still refused.

### Accuracy: no hallucinated specs
* The system prompt says to answer only from tool results, use their numbers as given, and say
  "I couldn't determine X" when a field is in `unavailable`.
* Every tool result has `sources` (what was actually read) and `unavailable` (what's missing and why).
* `temperature=0`. Calculations are done in Python, not by the LLM.
* Known caveats are passed along as `notes`: firmware max capacity can be wrong, the per-slot limit is an
  estimate, `MemTotal` is a bit below installed RAM, soldered RAM can't be upgraded.
* Parsing pitfalls handled: `dmidecode` slot counting by **block** (not by grepping `Size:`, which also
  matches `Volatile Size`, `Cache Size`…), `lsblk` `rota` as bool *or* `"0"/"1"` depending on version,
  disk sizes in decimal GB like the label on the box, `lspci` revision flags.

### Portability: distros, hardware, missing tools
* At start-up the app checks which programs exist and only gives the LLM tools that can work.
  The banner lists missing programs.
* Each tool has fallbacks (`lscpu` → `/proc/cpuinfo`, `dmidecode` → `/proc/meminfo`, NVIDIA → `nvidia-smi`,
  AMD → `/sys/class/drm`).
* `LC_ALL=C` keeps output in English on non-English systems.
* VMs and WSL are detected and the assistant explains that slots/GPU are hidden there.
* Uses `lsblk -J` (JSON) and `lspci -mm` (machine-readable) where available instead of scraping pretty output.

### Follow-ups
* The agent keeps the conversation (user turns, tool calls and tool results), trimmed by whole turns
  so tool calls and results stay paired. "and what about the GPU?" is resolved from context.
* Tool results are cached per session (1 h for static facts like CPU, 10–30 s for changing data like
  RAM usage and battery), so follow-ups are fast and consistent.

### Privacy
* `--provider ollama` runs a local model: **no data leaves the laptop**.
* With a cloud model, only the JSON of the tools actually used is sent. Serial numbers, UUIDs,
  MAC and IP addresses are **never collected**.
* `--offline` needs no model at all.

---

## 4. Limitations and next steps
* Board max-RAM comes from DMI, which some vendors fill incorrectly. A next step would be to look the
  model up in a vendor spec database.
* Replace the sudoers rule with a small polkit-authorised helper daemon for a packaged app.
* More tools: USB devices (`lsusb`), display/monitor info (EDID), sensors/temperatures.
* Evaluation set: a list of questions with expected answers, run against each model to compare accuracy.
