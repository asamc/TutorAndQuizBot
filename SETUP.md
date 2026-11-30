# Setup and Usage

Every command for this project, in the order you need them. For what the project *is*, the
architecture, and the threat-model rationale behind the secret scanning, see
[README.md](README.md).

Prefix everything with `uv run`. **There is no activation step** — this is identical on Windows,
Linux and macOS, which avoids the `source .venv/bin/activate` versus `.venv\Scripts\activate`
split.

---

## 1. Environment

### Install uv

| OS | Command |
|---|---|
| Linux / macOS | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `irm https://astral.sh/uv/install.ps1 \| iex` |

### Clone and create the environment

```bash
git clone https://github.com/asamc/TutorAndQuizBot.git
cd TutorAndQuizBot
uv sync
uv run pre-commit install    # required, see section 2
```

`uv sync` reads `.python-version` and `pyproject.toml`, fetches Python 3.12 if you do not have it,
creates `.venv`, and installs the locked dependencies including the hook tooling. No flags are
needed for ingest, embedding or indexing work.

`faiss-cpu` and `numpy` are in the default dependency set, not an extra: the `indexed` outcome is
unreachable without them, so they are as core as `pypdf`. They add about 25 MB. Prebuilt wheels
exist for every platform the team uses — macOS arm64 (14+) and x86_64 (15+), manylinux and musl on
x86_64 and aarch64, Windows amd64 and arm64 — so nothing is built from source.

`sentence-transformers` and `torch` were removed in TUT-66. `nomic-embed-text` runs through the
Ollama runtime the project already depends on (architecture doc 5.1), so the second inference stack
and its ~2–3 GB are gone, along with the Linux CPU-only `torch` index override that existed to keep
it from dragging in ~18 CUDA packages.

`pyside6-essentials` is also a default dependency, for the desktop UI in `ui/main.py`. It is the
core Qt modules only (QtCore, QtGui, QtWidgets), without the WebEngine, PDF and other add-ons that
the full `pyside6` package pulls in. It replaces the `ui` extra, which only ever held `streamlit`
and was never used.

**Linux only:** Qt needs one system library that pip cannot install. Without it the UI fails with
"Could not load the Qt platform plugin xcb":

```bash
sudo apt install libxcb-cursor0
```

Alternatively, on a Wayland desktop, launch with `QT_QPA_PLATFORM=wayland uv run python -m ui.main`.

### Without uv

```bash
pip install -r requirements.txt
pip install pre-commit detect-secrets pytest
```

`requirements.txt` is runtime-only, exported from `uv.lock`, so the hook and test tooling has to
be installed separately.

---

## 2. Secret scanning

Required once per clone. Without it the hooks do not fire for you.

```bash
uv run pre-commit install
```

Writes the hook into `.git/hooks/pre-commit`. It guards the keychain-held index encryption key
— see [README.md](README.md#secret-scanning) for why, and `docs/threat-model.md` section 4.3.

### What runs on every `git commit`

| Hook | Effect |
|---|---|
| `detect-secrets` | Scans staged changes against `.secrets.baseline` (`--baseline .secrets.baseline`) |
| `detect-private-key` | Catches SSH/PEM keys regardless of filename |
| `check-added-large-files` | `--maxkb=5000`; a 5 MB cap backstopping R2 against model weights or course PDFs that slip past `.gitignore` |
| `check-merge-conflict` | Blocks committed conflict markers |

A match exits non-zero and no commit is created.

### Run the hooks without committing

```bash
uv run pre-commit run --all-files
```

`--all-files` checks the whole tree instead of just staged changes. Use it after cloning, or
before a large push.

### Update the baseline

```bash
uv run detect-secrets scan --baseline .secrets.baseline
uv run detect-secrets audit .secrets.baseline
```

`scan --baseline` rewrites `.secrets.baseline` in place, keeping existing audit decisions.
`audit` steps through each finding interactively so you mark it real or false.

### Mark a genuine false positive inline

Preferred over disabling the hook:

```python
SOME_VALUE = "looks-random-but-is-not"  # pragma: allowlist secret
```

### Bypassing

```bash
git commit --no-verify              # skips all local hooks
SKIP=detect-secrets git commit      # skips one hook
```

Both exist; neither is a way out. CI re-runs a secret scan over the full history on every push,
and that is what gates a merge.

---

## 3. Ollama and the models

Needed for both ingest and the agents: ingest embeds every page through Ollama, so without it an
upload ends in `indexing_failed`.

| OS | Command |
|---|---|
| Linux | `curl -fsSL https://ollama.com/install.sh \| sh` |
| macOS | `brew install ollama` |
| Windows | Installer from [ollama.com/download](https://ollama.com/download) |

```bash
ollama pull llama3.2:3b        # chat: one model serves both agents via separate prompt profiles (TUT-57)
ollama pull nomic-embed-text   # embeddings: used by ingest and by every query
```

### The OS keychain

The index and stored documents are encrypted, and the manifest is signed, with a key held in the
OS keychain under the service `TutorAndQuizBot`. It is created the first time you ingest. There is
deliberately **no key-file fallback**: with no usable keychain, ingest and the agents refuse with
"The encryption key could not be read from the system keychain".

| OS | Keychain |
|---|---|
| macOS | Keychain Access, built in. Nothing to install |
| Windows | Credential Manager, built in. Nothing to install |
| Linux | A Secret Service provider such as GNOME Keyring or KWallet, unlocked in your desktop session. A headless box has none, so the app refuses there |

The key never leaves the keychain, so a store copied to another machine cannot be read. If the key
is lost, so is the store: run `uv run python -m ingest.cli --reset-store` and ingest again. The
test suite uses an in-memory key and never touches your keychain.

---

## 4. Verify your environment

Run each of these and check the result. No application code is needed.

| # | Command | Expected |
|---|---|---|
| 1 | `uv --version` | 0.13 or newer |
| 2 | `uv run python -V` | `Python 3.12.x` |
| 3 | `ollama --version` | 0.40 or newer |
| 4 | `ollama list` | `llama3.2:3b` and `nomic-embed-text` are listed |
| 5 | `ollama run llama3.2:3b "In one sentence: what does TLS protect?"` | A coherent sentence about TLS |

**6. Confirm Ollama is bound to loopback only.** This is the one check whose command differs per
OS. The result must show `127.0.0.1`, never `0.0.0.0` — otherwise the model is reachable from your
network, which breaks the trust boundary in the threat model.

The app enforces the other half itself: it refuses to send anything if `OLLAMA_HOST` points
anywhere but this machine. It cannot check what address the server listens on, so this step
stays manual.

| OS | Command |
|---|---|
| Linux | `ss -tln \| grep 11434` |
| macOS | `lsof -iTCP:11434 -sTCP:LISTEN` |
| Windows | `netstat -an \| findstr 11434` |

---

## 5. Running the ingest pipeline

Stages run in order: validate → hash → parse → screen → chunk → embed → index → store → record.
A flagged document stops at screening and nothing is stored or indexed.

Two things follow from that order. **Embedding needs Ollama**, so section 3 *is* a prerequisite for
ingesting — though not for `--list`, `--verify` or `--delete`, which deliberately work without a
model running. And **the manifest entry is written last**, as the commit point: a document that
fails to embed or index leaves nothing behind, so retrying is a plain re-upload. `--verify` reports
either kind of drift if it ever happens, and `--reindex` repairs an entry whose vectors are
missing.

### Ingest one or more files

```bash
uv run python -m ingest.cli data/documents/Lecture_1_slides.pdf
uv run python -m ingest.cli notes0.txt notes1.txt
```

`paths` is positional and variadic: one or more PDF or TXT files. DOCX is **rejected** despite
appearing in the README's component table — `python-docx` is not installed, and accepting a file
we cannot parse would surface later as `PARSE_FAILED` and read like a corrupt document.

### Flags

| Flag | Effect |
|---|---|
| `--chunks` | Print one line per chunk: document, page/slide, heading, character count. Metadata only; chunk text is never printed. |
| `--list` | Show the manifest: 16-char document id, filename, page count, chunk count, ingest timestamp. The id prefix shown here is what `--delete` takes. |
| `--verify` | Decrypt and re-hash every stored document against its recorded SHA-256 (TUT-23), **and** cross-check it against the index. Prints `ok` / `TAMPERED` (the stored copy fails to open) / `MISMATCH` (opens but hashes differently) / `missing` / `unindexed` / `COUNT` per document, plus `ORPHAN` for vectors with no manifest entry, and exits 1 if anything fails. The app runs the same check at startup and withholds failing documents. Needs no model. |
| `--reindex` | Index any recorded document whose vectors are missing, reading the stored bytes back and re-checking their hash first. The repair path for entries recorded before indexing existed. |
| `--delete ID [ID ...]` | Remove the document's **vectors, stored file and manifest entry** — in that order, so a crash never leaves content that retrieval can still answer from. Takes the id prefixes `--list` prints, or full 64-char ids. An ambiguous prefix is refused and names the candidates rather than guessing. Refuses outright if the index cannot be read, rather than deleting half the state. |
| `--all` | With `--delete` only: every recorded document. This is "purge everything recorded", not "purge test files" — run `--list` first. |
| `--reset-store` | Remove the index, the hash-named files in `data/documents` and the manifest, so you can ingest again from scratch. The way out of a store written before encryption, or one whose key is lost; it needs no key. Files in `data/documents` under their own names (lecture decks) and the keychain key are left alone. |
| `--yes` | Skip the confirmation prompt. Required when stdin is not a terminal, so CI cannot silently wipe state. |

```bash
uv run python -m ingest.cli --chunks notes0.txt
uv run python -m ingest.cli --list
uv run python -m ingest.cli --verify
uv run python -m ingest.cli --delete 83e080edc119614d a641aaf772d53290
uv run python -m ingest.cli --yes --delete --all
```

`--delete` only touches files the manifest points at, so documents sitting in `data/documents`
under their original names are unreachable from it.

**Do not run any of this under `sudo`.** Nothing needs root; it writes only to `data/documents`
and `~/.tutorandquizbot`. One elevated run leaves root-owned artifacts that a later `--delete`
cannot remove.

The manifest lives at `~/.tutorandquizbot/manifest.json`, outside `data/` by design so tampering
with documents cannot rewrite their hashes, and it is signed with a key from the keychain so it
cannot be rewritten without that key either. `data/` is entirely gitignored (`**/data`), so nothing
you ingest is ever committed, and a fresh clone starts with an empty manifest even if
`data/documents` already has files in it.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Every file got through |
| 1 | A rejection, parse failure, injection flag, verify mismatch, or a failed delete |

---

## 6. Tests

```bash
uv run pytest                            # whole suite
uv run pytest -q                         # quiet, one line per file
uv run pytest tests/test_patterns.py     # pattern hygiene only
uv run pytest -k screener                # match test names
```

`pyproject.toml` sets `pythonpath = ["."]` and `testpaths = ["tests"]`, so `import ingest` works
without installing the package — there is no `[build-system]`, this is a uv virtual project.

Expect one pre-existing failure,
`test_parser.py::test_parse_failed_message_never_quotes_the_document`. It depends on a real deck
in `data/`, which is gitignored, so it skips on a fresh clone and in CI.
