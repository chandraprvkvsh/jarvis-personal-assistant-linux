# Third-party notices

Jarvis's own code is MIT licensed (see `LICENSE`). The only third-party material bundled in this repository is the two Unicode
data files and the NHS website text in the safety data files (both at the end). Packages come from PyPI and models are
downloaded by you, under their own terms.

## Python packages

The base install uses permissive licences (MIT, BSD, Apache-2.0, PSF-2.0), plus `certifi` (MPL-2.0). These optional
extras need a closer look:

| Extra | Package | Licence | What it means |
|---|---|---|---|
| `voice` | `phonemizer-fork`, and the espeak-ng library inside `espeakng-loader` (pulled in by `kokoro-onnx`) | GPL-3.0-or-later | Fine to use. If you *redistribute* an environment or image that contains them, the GPL applies to that bundle. `./install.sh --no-voice` avoids them. |
| `--piper` | `piper-tts` | GPL-3.0-or-later | Installed in its own environment and run as a separate program. |
| `voice-cuda`, `--gpu-tts` | `nvidia-*-cu12` | NVIDIA proprietary | Only installed when an NVIDIA GPU is found or you ask for it. |
| `voice` | `kokoro-onnx`, `onnxruntime`, `faster-whisper` | MIT | |

## Models (downloaded by `pa models fetch`, never bundled)

| Model | Licence | Default? |
|---|---|---|
| Whisper, faster-whisper conversions (`whisper-*`) | MIT | yes |
| Kokoro-82M voices | Apache-2.0 | yes |
| Silero VAD | MIT | yes |
| Piper `lessac` voice | repository tagged MIT; read the voice's model card for its dataset terms | no, `--piper` |
| bge-small-en-v1.5 | MIT | no, `pa embed` |
| Parakeet TDT 0.6b v2 | CC BY 4.0 | macOS only |
| openWakeWord "hey jarvis" and its feature models | **CC BY-NC-SA 4.0: non-commercial use only** | **no**, `pa models fetch wake-hey-jarvis` |

Licences can change: check the model's own page before you rely on this table, above all for commercial use.

## Search container

`deploy/searxng/` holds only settings. The SearXNG image it pulls is AGPL-3.0.

## Unicode data

These files are derived from Unicode data files and remain under the Unicode License V3:

- `src/personal_assistant/agent/vitalis_rules/data/confusables_ascii.v1.txt`
- `src/personal_assistant/agent/vitalis_rules/data/default_ignorable.v1.txt`

## NHS website content

Contains public sector information licensed under the Open Government Licence v3.0.

- Licence: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
- NHS website terms: https://www.nhs.uk/our-policies/terms-and-conditions/ (checked 2026-12-28)
- Where: some sign lists and helpline text in `src/personal_assistant/agent/vitalis_rules/data/red_flags.v1.yaml` and
  `resources.v1.yaml`. Page links and check dates are in
  [Vitalis `SOURCES.md`](https://github.com/chandraprvkvsh/vitalis/blob/main/src/vitalis/safety/data/SOURCES.md).

The text is shortened, partly reworded and not refreshed from the NHS website, so it does not carry NHS clinical
approval. The NHS does not endorse this project. The MIT licence does not cover this material.

## Unicode License V3

```text
COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```
