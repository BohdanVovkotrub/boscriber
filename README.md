# BoScriber

BoScriber is a browser-based speech-to-text app for audio files, video files, and microphone recordings. Transcription runs on your device using Whisper models and [MWEX (Mobile Whisper EXecution)](https://github.com/BohdanVovkotrub/mwex), a WebGPU/WGSL inference engine.

**Live demo:** [bohdanvovkotrub.github.io/boscriber](https://bohdanvovkotrub.github.io/boscriber/)

## Features

- Transcribe audio and video files, or dictate from a microphone.
- Choose automatic language detection or select a language.
- Review, edit, and export transcripts as TXT, SRT, VTT, or Markdown.
- Keep transcript history in your browser.
- Cache the app and downloaded models for offline use, subject to browser storage limits.
- Run Whisper Large-v3 Turbo locally in the browser on iPhone using MWEX, the WebGPU/WGSL engine I created. Verified on iPhone 16e.

### Use Large-v3 Turbo on iPhone

Large-v3 Turbo is not the default model on phones. In BoScriber, open **Settings** and select **Large-v3 Turbo · 809M · MWEX / ONNX** under **Model**. Leave **Compute** set to **Auto** (iOS automatically uses MWEX GPU for supported file transcription), or select **MWEX (GPU)** explicitly. Then choose an audio or video file; MWEX currently supports file transcription, not microphone recording. No separate iPhone system setting needs to be enabled. The model downloads on its first use, so keep the page open until it finishes.

## Privacy and offline use

With local Whisper or MWEX inference, your recordings are processed in the browser and are not uploaded to BoScriber. An internet connection is required to download a model the first time. After the app and model are cached, they may work offline if the browser retains the required data.

The optional Apple system speech recognition service may send audio to Apple and is subject to Apple's terms. This is separate from local Whisper and MWEX inference.

The GitHub Pages demo is static hosting. Its transcription features run in the browser, while local-network certificate downloads and debug-log uploads require running BoScriber with its optional local server.

## Run BoScriber

BoScriber is currently run from its source repository; Node.js 22.12 or later is required.

### Windows

1. Download and extract this repository.
2. Run `install.bat`. If you will use BoScriber only on this computer, decline the optional local TLS certificate setup.
3. In the project folder, run `npm run dev` and open the local address shown in the terminal.
4. Choose a file or select microphone recording, then choose a model and language.

### macOS and Linux

Install Node.js 22.12 or later, then run `npm ci` followed by `npm run dev`. Open the local address shown in the terminal.

### Use from another device on your local network

On Windows, run `install.bat` and complete the optional local certificate setup, then run `start.bat`. Open the HTTPS address it displays on your phone or tablet and follow the in-app instructions to trust the local certificate. This setup is for your local network; do not expose the development server or its certificate publicly. Stop it with `stop.bat`.

## Development

Install dependencies with `npm ci`. Run `npm run build` to create a production build and `npm run test:unit` to run the Node.js unit tests. PowerShell tests require Pester and can be run with `Invoke-Pester -Path tests`.

## Security and licenses

- [Security policy](SECURITY.md)
- [Third-party notices](THIRD-PARTY-NOTICES.md)
- [MWEX project](https://github.com/BohdanVovkotrub/mwex)
