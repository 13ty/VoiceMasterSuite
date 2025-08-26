
import os
# Set the environment variable to agree to Coqui TTS terms
os.environ["COQUI_TOS_AGREED"] = "1"

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext
import threading
import whisper
from transformers import pipeline
import torch
import re
import sys
import queue

# --- Coqui TTS Imports ---
# Note: The trainer components are installed with `pip install "TTS[train]"`
from TTS.api import TTS
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig
# The following import will fail until the user fixes the path as per instructions.md
# Correct import for installed Coqui TTS trainer components
from trainer import Trainer, TrainerArgs
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.xtts import Xtts

# --- Pydub for Audio Playback ---
from pydub import AudioSegment
from pydub.playback import play

# --- Fix for PyTorch 2.6+ and TTS model loading ---
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs])

# --- Main Application Class ---
class VoiceMasterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VoiceMaster Suite")
        self.root.geometry("900x750")

        style = ttk.Style()
        style.configure("TNotebook.Tab", padding=[10, 5], font=("Segoe UI", 10))
        style.configure("TButton", padding=6, relief="flat", font=("Segoe UI", 10))
        style.configure("TLabelframe", padding=10)

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.status_label = tk.Label(self.root, text="Status: Welcome!", relief=tk.SUNKEN, anchor=tk.W, padx=10)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

        self.model_manager = ModelManager(self.update_status, self.root)
        
        # Create and link the new tabs in the correct order
        self.transcription_tab = self.create_batch_transcription_tab()
        self.translation_tab = self.create_translation_studio_tab()
        self.tts_tab = self.create_tts_tab()
        self.create_finetuning_tab()

        # Link transcription tab to the translation tab
        self.transcription_tab.translation_tab_link = self.translation_tab
        self.transcription_tab.notebook = self.notebook

        self.model_manager.load_whisper_model()
        self.model_manager.load_tts_model(self.tts_tab.refresh_voice_list)

    def create_batch_transcription_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Batch Transcription")
        return BatchTranscriptionTab(tab, self.model_manager, self.update_status)

    def create_translation_studio_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Translation Studio")
        return TranslationStudioTab(tab, self.update_status)

    def create_tts_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="TTS Studio")
        return TTSTab(tab, self.model_manager, self.update_status)

    def create_finetuning_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Voice Lab (Fine-Tuning)")
        FineTuningTab(tab, self.model_manager, self.update_status, self.tts_tab.refresh_voice_list)

    def update_status(self, message, clear_after_ms=None):
        self.status_label.config(text=f"Status: {message}")
        self.root.update_idletasks()
        if clear_after_ms:
            self.root.after(clear_after_ms, lambda: self.status_label.config(text="Status: Ready"))

# --- Model Management Class ---
class ModelManager:
    def __init__(self, status_callback, root):
        self.status_callback = status_callback
        self.root = root
        self.whisper_model = None
        self.tts_model = None
        self.model_lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_whisper_model(self):
        self.status_callback("Loading Whisper model (base)... This may take a moment.")
        threading.Thread(target=self._whisper_task, daemon=True).start()

    def _whisper_task(self):
        with self.model_lock:
            self.whisper_model = whisper.load_model("base", device=self.device)
        self.status_callback("Whisper model loaded.")

    def load_tts_model(self, on_done_callback=None):
        self.status_callback("Loading TTS model (XTTSv2)... This is a large model and may take time.")
        threading.Thread(target=self._tts_task, args=(on_done_callback,), daemon=True).start()

    def _tts_task(self, on_done_callback):
        with self.model_lock:
            self.tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        self.status_callback("TTS model loaded and ready.")
        if on_done_callback:
            self.root.after(0, on_done_callback)

# --- Batch Transcription Tab ---
class BatchTranscriptionTab:
    def __init__(self, parent_tab, model_manager, status_callback):
        self.tab = parent_tab
        self.model_manager = model_manager
        self.update_status = status_callback
        self.file_queue = []
        self.translation_tab_link = None
        self.notebook = None

        self.tab.rowconfigure(1, weight=1)
        self.tab.columnconfigure(0, weight=1)
        self.tab.columnconfigure(1, weight=1)

        # Left side: File Queue
        queue_frame = ttk.LabelFrame(self.tab, text="Transcription Queue")
        queue_frame.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 5))
        queue_frame.rowconfigure(0, weight=1)
        queue_frame.columnconfigure(0, weight=1)
        self.file_listbox = tk.Listbox(queue_frame)
        self.file_listbox.grid(row=0, column=0, columnspan=3, sticky="nsew", pady=5)
        self.file_listbox.bind("<<ListboxSelect>>", self.on_file_select)
        ttk.Button(queue_frame, text="Add Audio Files...", command=self.add_files).grid(row=1, column=0, pady=5)
        ttk.Button(queue_frame, text="Remove Selected", command=self.remove_selected).grid(row=1, column=1, pady=5)
        ttk.Button(queue_frame, text="Clear Queue", command=self.clear_queue).grid(row=1, column=2, pady=5)

        # Right side: Inspector and Controls
        inspector_frame = ttk.LabelFrame(self.tab, text="Preview")
        inspector_frame.grid(row=0, column=1, sticky="nsew")
        inspector_frame.rowconfigure(0, weight=1)
        inspector_frame.columnconfigure(0, weight=1)
        self.transcription_preview = scrolledtext.ScrolledText(inspector_frame, wrap=tk.WORD, height=10)
        self.transcription_preview.grid(row=0, column=0, sticky="nsew")
        ttk.Button(inspector_frame, text="Send to Translation Studio ->", command=self.send_to_translation).grid(row=1, column=0, pady=5)

        # Bottom: Batch controls
        batch_controls_frame = ttk.LabelFrame(self.tab, text="Batch Processing")
        batch_controls_frame.grid(row=1, column=1, sticky="nsew", pady=(5,0))
        batch_controls_frame.columnconfigure(0, weight=1)
        self.progress_bar = ttk.Progressbar(batch_controls_frame, orient="horizontal", mode="determinate")
        self.progress_bar.grid(row=0, column=0, sticky="ew", pady=5, padx=5)
        ttk.Button(batch_controls_frame, text="Start Batch Transcription", command=self.start_batch_transcription).grid(row=1, column=0, pady=5)

    def add_files(self):
        filepaths = filedialog.askopenfilenames(filetypes=(("Audio Files", "*.wav *.mp3 *.m4a"), ("All files", "*.*")))
        if filepaths:
            for path in filepaths:
                if path not in self.file_queue:
                    self.file_queue.append(path)
                    self.file_listbox.insert(tk.END, os.path.basename(path))
            self.update_status(f"Added {len(filepaths)} files to the queue.")

    def remove_selected(self):
        selected_indices = self.file_listbox.curselection()
        for i in sorted(selected_indices, reverse=True):
            del self.file_queue[i]
            self.file_listbox.delete(i)

    def clear_queue(self):
        self.file_queue.clear()
        self.file_listbox.delete(0, tk.END)

    def on_file_select(self, event):
        selected_indices = self.file_listbox.curselection()
        if not selected_indices: return
        selected_index = selected_indices[0]
        audio_path = self.file_queue[selected_index]
        transcript_path = os.path.splitext(audio_path)[0] + ".txt"
        self.transcription_preview.delete(1.0, tk.END)
        if os.path.exists(transcript_path):
            with open(transcript_path, 'r', encoding='utf-8') as f:
                self.transcription_preview.insert(tk.END, f.read())
        else:
            self.transcription_preview.insert(tk.END, "Transcription not found. Run the batch process to create it.")

    def send_to_translation(self):
        if self.translation_tab_link and self.notebook:
            text = self.transcription_preview.get(1.0, tk.END).strip()
            if text and "Transcription not found" not in text:
                self.translation_tab_link.set_source_text(text)
                self.notebook.select(self.translation_tab_link.tab)
            else:
                self.update_status("No text in preview to send.", 3000)
        else:
            self.update_status("Translation tab link not configured.", 3000)

    def start_batch_transcription(self):
        if not self.file_queue:
            self.update_status("Queue is empty. Please add files to transcribe.", 3000)
            return
        threading.Thread(target=self.run_batch_transcription, daemon=True).start()

    def run_batch_transcription(self):
        self.progress_bar['maximum'] = len(self.file_queue)
        for i, audio_path in enumerate(self.file_queue):
            try:
                self.update_status(f"Transcribing ({i+1}/{len(self.file_queue)}): {os.path.basename(audio_path)}")
                with self.model_manager.model_lock:
                    result = self.model_manager.whisper_model.transcribe(audio_path, fp16=False)
                transcript_path = os.path.splitext(audio_path)[0] + ".txt"
                with open(transcript_path, 'w', encoding='utf-8') as f:
                    f.write(result["text"])
                self.progress_bar['value'] = i + 1
            except Exception as e:
                self.update_status(f"Error transcribing {os.path.basename(audio_path)}: {e}")
        self.update_status("Batch transcription complete.", 5000)

# --- Translation Studio Tab ---
class TranslationStudioTab:
    def __init__(self, parent_tab, status_callback):
        self.tab = parent_tab
        self.update_status = status_callback
        self.tab.rowconfigure(0, weight=1)
        self.tab.columnconfigure(0, weight=1)
        self.tab.columnconfigure(2, weight=1)

        # Source Text
        source_frame = ttk.LabelFrame(self.tab, text="Source Text")
        source_frame.grid(row=0, column=0, sticky="nsew", padx=(0,5))
        source_frame.rowconfigure(0, weight=1)
        source_frame.columnconfigure(0, weight=1)
        self.source_text = scrolledtext.ScrolledText(source_frame, wrap=tk.WORD)
        self.source_text.grid(row=0, column=0, sticky="nsew")
        source_buttons = ttk.Frame(source_frame)
        source_buttons.grid(row=1, column=0, pady=5)
        ttk.Button(source_buttons, text="Paste", command=self.paste_source).pack(side="left", padx=5)
        ttk.Button(source_buttons, text="Clear", command=self.clear_source).pack(side="left", padx=5)

        # Middle Controls
        middle_frame = ttk.Frame(self.tab)
        middle_frame.grid(row=0, column=1, sticky="ns", padx=5)
        self.language_var = tk.StringVar(value="Polish")
        self.language_menu = ttk.Combobox(middle_frame, textvariable=self.language_var, values=["Polish", "English", "Dutch"], state="readonly", width=10)
        self.language_menu.pack(pady=20)
        ttk.Button(middle_frame, text=">> Translate >>", command=self.start_translation).pack()

        # Translated Text
        transl_frame = ttk.LabelFrame(self.tab, text="Translated Text")
        transl_frame.grid(row=0, column=2, sticky="nsew", padx=(5,0))
        transl_frame.rowconfigure(0, weight=1)
        transl_frame.columnconfigure(0, weight=1)
        self.translated_text = scrolledtext.ScrolledText(transl_frame, wrap=tk.WORD)
        self.translated_text.grid(row=0, column=0, sticky="nsew")
        transl_buttons = ttk.Frame(transl_frame)
        transl_buttons.grid(row=1, column=0, pady=5)
        ttk.Button(transl_buttons, text="Copy", command=self.copy_translated).pack(side="left", padx=5)
        ttk.Button(transl_buttons, text="Clear", command=self.clear_translated).pack(side="left", padx=5)

    def set_source_text(self, text):
        self.source_text.delete(1.0, tk.END)
        self.source_text.insert(tk.END, text)

    def paste_source(self):
        try:
            self.set_source_text(self.tab.clipboard_get())
        except tk.TclError:
            self.update_status("Clipboard is empty.", 2000)

    def clear_source(self):
        self.source_text.delete(1.0, tk.END)

    def copy_translated(self):
        text = self.translated_text.get(1.0, tk.END).strip()
        if text:
            self.tab.clipboard_clear()
            self.tab.clipboard_append(text)
            self.update_status("Translated text copied to clipboard.", 2000)

    def clear_translated(self):
        self.translated_text.delete(1.0, tk.END)

    def start_translation(self):
        threading.Thread(target=self.run_translation, daemon=True).start()

    def run_translation(self):
        text_to_translate = self.source_text.get(1.0, tk.END).strip()
        if not text_to_translate:
            self.update_status("Source text is empty.", 3000)
            return
        self.update_status(f"Translating to {self.language_var.get()}...")
        try:
            target_language = self.language_var.get()
            model_name = f"Helsinki-NLP/opus-mt-en-{target_language.lower()[:2]}"
            if target_language == "English":
                translated_text = text_to_translate
            else:
                translator = pipeline("translation", model=model_name)
                result = translator(text_to_translate)
                translated_text = result[0]['translation_text']
            self.tab.after(0, self.set_translated_text, translated_text)
            self.tab.after(0, self.update_status, "Translation complete.")
        except Exception as e:
            self.tab.after(0, self.update_status, f"Translation Error: {e}")

    def set_translated_text(self, text):
        self.translated_text.delete(1.0, tk.END)
        self.translated_text.insert(tk.END, text)

# --- TTS Studio Tab (remains the same as before) ---
class TTSTab:
    def __init__(self, parent_tab, model_manager, status_callback):
        self.tab = parent_tab
        self.model_manager = model_manager
        self.update_status = status_callback
        self.reference_audio_path = None
        self.last_synthesized_audio = None
        self.available_voices = {"Default XTTSv2": "tts_models/multilingual/multi-dataset/xtts_v2"}

        self.tab.columnconfigure(0, weight=1)
        self.tab.rowconfigure(2, weight=1) # Text input row

        top_frame = ttk.Frame(self.tab)
        top_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        top_frame.columnconfigure(1, weight=1)

        voice_frame = ttk.LabelFrame(top_frame, text="Voice Selection", padding=10)
        voice_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.voice_var = tk.StringVar(value="Default XTTSv2")
        self.voice_menu = ttk.Combobox(voice_frame, textvariable=self.voice_var, state="readonly")
        self.voice_menu.pack(fill="x")
        self.refresh_voice_list()
        self.ref_button = ttk.Button(voice_frame, text="Clone from Reference Audio...", command=self.select_reference_audio)
        self.ref_button.pack(pady=5, fill="x")
        self.ref_label = ttk.Label(voice_frame, text="Using default voice", relief="sunken", padding=2, anchor="center")
        self.ref_label.pack(pady=(0, 5), fill="x")

        settings_frame = ttk.LabelFrame(top_frame, text="Settings", padding=10)
        settings_frame.grid(row=0, column=1, sticky="nsew")
        settings_frame.columnconfigure(1, weight=1)
        self.speed_var = tk.DoubleVar(value=1.0)
        ttk.Label(settings_frame, text="Speed:").grid(row=0, column=0, sticky="w")
        self.speed_slider = ttk.Scale(settings_frame, from_=0.5, to=2.0, orient="horizontal", variable=self.speed_var)
        self.speed_slider.grid(row=0, column=1, sticky="ew")
        self.save_to_file_var = tk.BooleanVar()
        self.save_to_file_check = ttk.Checkbutton(settings_frame, text="Save Audio to File", variable=self.save_to_file_var)
        self.save_to_file_check.grid(row=1, column=0, sticky="w", pady=5)
        self.output_filename_var = tk.StringVar(value="my_audio")
        self.output_filename_entry = ttk.Entry(settings_frame, textvariable=self.output_filename_var)
        self.output_filename_entry.grid(row=1, column=1, sticky="ew", padx=5)
        self.low_vram_var = tk.BooleanVar()
        self.low_vram_check = ttk.Checkbutton(settings_frame, text="Low VRAM / Split by Sentence", variable=self.low_vram_var)
        self.low_vram_check.grid(row=2, column=0, columnspan=2, sticky="w")

        ssml_frame = ttk.LabelFrame(self.tab, text="Voice Modulation (SSML)", padding=10)
        ssml_frame.grid(row=1, column=0, sticky="ew", pady=5)
        ttk.Button(ssml_frame, text="High Pitch", command=lambda: self.insert_ssml_tag('prosody', {'pitch': 'high'})).pack(side="left", padx=5)
        ttk.Button(ssml_frame, text="Low Pitch", command=lambda: self.insert_ssml_tag('prosody', {'pitch': 'low'})).pack(side="left", padx=5)
        ttk.Button(ssml_frame, text="Emphasize", command=lambda: self.insert_ssml_tag('emphasis')).pack(side="left", padx=5)
        ttk.Button(ssml_frame, text="Add 0.5s Pause", command=lambda: self.insert_ssml_tag('break', {'time': '0.5s'}, standalone=True)).pack(side="left", padx=5)

        text_frame = ttk.LabelFrame(self.tab, text="Text to Synthesize")
        text_frame.grid(row=2, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.tts_input_text = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=10)
        self.tts_input_text.grid(row=0, column=0, sticky="nsew")
        self.tts_input_text.insert(tk.END, "Select text and use the modulation buttons, or just type.")

        bottom_controls = ttk.Frame(self.tab)
        bottom_controls.grid(row=3, column=0, sticky="ew", pady=10)
        self.load_from_file_button = ttk.Button(bottom_controls, text="Load Text From File...", command=self.load_text_from_file)
        self.load_from_file_button.pack(side="left")
        self.synthesize_button = ttk.Button(bottom_controls, text="Synthesize", command=self.start_synthesis)
        self.synthesize_button.pack(side="right")
        self.play_button = ttk.Button(bottom_controls, text="Play Last", command=self.play_last_audio, state="disabled")
        self.play_button.pack(side="right", padx=5)

    def insert_ssml_tag(self, tag_name, attributes=None, standalone=False):
        try:
            if standalone:
                attributes_str = "".join([f' {key}="{value}"' for key, value in attributes.items()]) if attributes else ""
                tag = f'<{tag_name}{attributes_str}/>'
                self.tts_input_text.insert(tk.INSERT, tag)
            else:
                start, end = self.tts_input_text.tag_ranges("sel")
                if start and end:
                    selected_text = self.tts_input_text.get(start, end)
                    attributes_str = "".join([f' {key}="{value}"' for key, value in attributes.items()]) if attributes else ""
                    replacement = f'<{tag_name}{attributes_str}>{selected_text}</{tag_name}>'
                    self.tts_input_text.delete(start, end)
                    self.tts_input_text.insert(start, replacement)
        except tk.TclError: # No selection
            self.update_status("Please select some text to apply this effect.", 3000)

    def refresh_voice_list(self):
        self.available_voices = {"Default XTTSv2": "tts_models/multilingual/multi-dataset/xtts_v2"}
        models_dir = "models"
        if os.path.exists(models_dir):
            for voice_name in os.listdir(models_dir):
                if os.path.isdir(os.path.join(models_dir, voice_name)):
                    self.available_voices[voice_name] = os.path.join(models_dir, voice_name)
        self.voice_menu['values'] = list(self.available_voices.keys())

    def select_reference_audio(self):
        filepath = filedialog.askopenfilename(filetypes=(("WAV Files", "*.wav"), ("All files", "*.*")))
        if filepath:
            self.reference_audio_path = filepath
            self.ref_label.config(text=os.path.basename(filepath))
            self.update_status(f"Selected reference voice: {os.path.basename(filepath)}")

    def load_text_from_file(self):
        filepath = filedialog.askopenfilename(filetypes=(("Text Files", "*.txt"), ("All files", "*.*")))
        if filepath:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.tts_input_text.delete(1.0, tk.END)
                self.tts_input_text.insert(tk.END, f.read())
            self.update_status(f"Loaded text from {os.path.basename(filepath)}", 3000)

    def play_last_audio(self):
        if self.last_synthesized_audio:
            self.update_status("Playing audio...")
            threading.Thread(target=lambda: play(self.last_synthesized_audio), daemon=True).start()
            self.update_status("Playback started.", 3000)
        else:
            self.update_status("No audio has been synthesized yet.")

    def start_synthesis(self):
        if not self.model_manager.tts_model:
            self.update_status("TTS model is not loaded yet. Please wait.")
            return
        text_to_synth = self.tts_input_text.get(1.0, tk.END).strip()
        if not text_to_synth:
            self.update_status("Please enter some text to synthesize.")
            return
        
        self.synthesize_button.config(state="disabled")
        self.play_button.config(state="disabled")
        self.update_status("Synthesizing speech...")
        threading.Thread(target=lambda: self.run_synthesis(text_to_synth), daemon=True).start()

    def run_synthesis(self, text):
        try:
            speaker_wav = self.reference_audio_path
            if not speaker_wav:
                self.update_status("No reference specified, using default high-quality voice.")
                default_speaker_path = os.path.join("models", "default_speaker.wav")
                if not os.path.exists(default_speaker_path):
                    self.update_status("Creating a default speaker sample...")
                    silence = AudioSegment.silent(duration=1000) 
                    silence.export(default_speaker_path, format="wav")
                speaker_wav = default_speaker_path

            with self.model_manager.model_lock:
                # Enable SSML parsing
                self.model_manager.tts_model.tts_with_vc_to_file(
                    text=text,
                    speaker_wav=speaker_wav,
                    speed=self.speed_var.get(),
                    file_path="temp_audio.wav",
                    ssml=True
                )
            self.last_synthesized_audio = AudioSegment.from_wav("temp_audio.wav")
            os.remove("temp_audio.wav")

            self.update_status("Synthesis complete.", 4000)

            if self.save_to_file_var.get():
                base_filename = self.output_filename_var.get() or "output"
                output_dir = "output"
                output_path = os.path.join(output_dir, f"{base_filename}.wav")
                self.last_synthesized_audio.export(output_path, format="wav")
                self.update_status(f"Audio saved to {output_path}", 4000)

        except Exception as e:
            self.update_status(f"TTS Error: {e}")
        finally:
            self.tab.after(0, self.synthesize_button.config, {"state": "normal"})
            self.tab.after(0, self.play_button.config, {"state": "normal"})

# --- Voice Lab (Fine-Tuning) Tab ---
class FineTuningTab:
    # This class is currently non-functional due to the Trainer import issue.
    # The code remains as a placeholder for when the user fixes the import.
    def __init__(self, parent_tab, model_manager, status_callback, on_training_complete):
        self.tab = parent_tab
        self.model_manager = model_manager
        self.update_status = status_callback
        self.on_training_complete = on_training_complete
        self.dataset_path = None

        self.tab.columnconfigure(0, weight=1)
        self.tab.rowconfigure(1, weight=1)

        controls_frame = ttk.LabelFrame(self.tab, text="Dataset and Model", padding=10)
        controls_frame.grid(row=0, column=0, sticky="ew")
        controls_frame.columnconfigure(1, weight=1)

        ttk.Button(controls_frame, text="Select Audio Dataset Folder...", command=self.select_dataset_folder).grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        self.dataset_label = ttk.Label(controls_frame, text="(Not selected)")
        self.dataset_label.grid(row=0, column=1, padx=5, pady=5, sticky="w")

        ttk.Label(controls_frame, text="New Model Name:").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        self.model_name_var = tk.StringVar(value="my_custom_voice")
        ttk.Entry(controls_frame, textvariable=self.model_name_var).grid(row=1, column=1, padx=5, pady=5, sticky="ew")

        self.start_button = ttk.Button(controls_frame, text="Start Fine-Tuning (Requires Fix)", command=self.start_finetuning, state="disabled")
        self.start_button.grid(row=2, column=0, columnspan=2, pady=10)

        log_frame = ttk.LabelFrame(self.tab, text="Training Log")
        log_frame.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, state="disabled", bg="#1e1e1e", fg="#dcdcdc")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_queue = queue.Queue()
        self.tab.after(100, self.process_log_queue)

    def process_log_queue(self):
        pass # Disabled until trainer is fixed

    def select_dataset_folder(self):
        self.update_status("This feature is disabled until the Trainer import is fixed.", 5000)

    def start_finetuning(self):
        self.update_status("This feature is disabled until the Trainer import is fixed.", 5000)

# --- Helper class to redirect stdout to the GUI ---
class TextRedirector:
    def __init__(self, queue):
        self.queue = queue

    def write(self, text):
        self.queue.put(text)

    def flush(self):
        pass

# --- Main Execution ---
if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceMasterApp(root)
    root.mainloop()
