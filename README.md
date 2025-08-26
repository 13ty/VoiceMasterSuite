
# VoiceMaster Suite

## Overview

VoiceMaster Suite is a comprehensive, user-friendly desktop application designed for a complete audio processing pipeline. It leverages state-of-the-art AI models to provide transcription, translation, and advanced text-to-speech (TTS) with voice cloning capabilities.

This tool is built for content creators, researchers, and developers who need to work with voice and audio across multiple languages.

## Features

- **Tabbed Interface**: A clean, organized workspace with separate tabs for each major function.
- **Transcription & Translation**:
  - Transcribe audio files (`.wav`, `.mp3`, etc.) in multiple languages (English, Polish, Dutch) using OpenAI's Whisper.
  - Translate the transcribed text to your language of choice.
- **Text-to-Speech (TTS) Studio**:
  - Synthesize text into high-quality speech using a powerful XTTSv2 model.
  - **Voice Cloning**: Use any `.wav` file as a reference to clone a voice for synthesis.
  - **Default Voice**: Synthesize speech without a reference audio using a high-quality default voice.
  - **Speed Control**: Adjust the tempo of the generated speech with a slider.
  - **File I/O**: Load text directly from `.txt` files and save generated audio to an `output` directory with custom filenames.
  - **Low VRAM / Streaming Mode**: Synthesize long texts efficiently by splitting them into sentences, which can be saved as individual, numbered audio files.
- **Voice Lab (Fine-Tuning)**:
  - (In Development) A dedicated interface to fine-tune a new, high-quality voice model on your own dataset.

## Setup and Installation

This project requires a specific environment to handle the complex AI/ML libraries.

### 1. Prerequisites

- **Python 3.11**: The application requires Python 3.11. You can download it from the official Python website.
- **`uv` Package Manager**: We use `uv` for fast and reliable environment management. Install it via pip: `pip install uv`.
- **Microsoft C++ Build Tools**: On Windows, these are required to compile some of the dependencies. 
  - Download the installer from [https://visualstudio.microsoft.com/visual-cpp-build-tools/](https://visualstudio.microsoft.com/visual-cpp-build-tools/).
  - During installation, select the **"Desktop development with C++"** workload.
- **Git**: You may need Git installed for some package dependencies.

### 2. Environment Setup

1.  **Create the Virtual Environment**: Open a terminal in the `VoiceMasterSuite` project directory and run the following command to create a virtual environment using Python 3.11:
    ```sh
    uv venv -p python3.11 venv-tts
    ```

2.  **Install Dependencies**: Use `uv` to install all the required packages from the `requirements.txt` file.
    ```sh
    uv pip install -r requirements.txt --python venv-tts/bin/python
    ```
    (Note: On Windows, the python path might be `venv-tts\Scripts\python.exe`)

## How to Run the Application

Once the setup is complete, run the main application script from the project root directory:

```sh
# On Windows
.\venv-tts\Scripts\python.exe .\app.py

# On macOS/Linux
./venv-tts/bin/python ./app.py
```

The application window will launch, and the AI models will begin loading in the background. Please wait for the status bar to indicate that all models are ready.

## Usage Guide

### Transcription & Translation Tab

1.  Click **"Select Audio File"** to choose your `.mp3` or `.wav` file.
2.  Click **"1. Transcribe"**. The text will appear in the left-hand box.
3.  Select a target language from the dropdown menu.
4.  Click **"2. Translate"**. The translation will appear in the right-hand box.

### Text-to-Speech Studio Tab

- **To use the default voice**: Simply type your text and click **"Synthesize"**. Then click **"Play Last"** to listen.
- **To clone a new voice**: Click **"Clone from Reference Audio..."** and select a clear `.wav` file (10-15 seconds is ideal). The file name will appear above. Then, type your text, click **"Synthesize"**, and **"Play Last"**.
- **Saving Audio**: Check the **"Save Audio to File"** box and provide a base filename in the entry field next to it.
- **Splitting Output**: If you check both **"Save Audio"** and **"Low VRAM"**, the application will save the synthesized audio as multiple numbered files (e.g., `your_name(1).wav`, `your_name(2).wav`, etc.) in the `output` folder.

### Voice Lab (Fine-Tuning) Tab

This feature allows you to train a new, high-quality model on a specific voice. 

**Dataset Requirements**:

1.  Create a folder for your dataset (e.g., `my_voice_dataset`).
2.  Inside, place all your audio clips as **`.wav` files**. They should be clean, clear, and ideally 3-10 seconds long.
3.  In the same folder, create a file named **`metadata.csv`**.
4.  For each `.wav` file, add a line to `metadata.csv` in the following format:
    ```
    wav_filename.wav|This is the exact transcription of the audio.
    another_clip.wav|This is the text spoken in the second clip.
    ```

Once the feature is implemented, you will select this folder to begin the training process.
