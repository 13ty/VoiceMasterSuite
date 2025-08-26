# Instructions for Final Voice Lab Fix

Thank you for building the VoiceMaster Suite!

There is one final issue that needs to be resolved to make the **"Voice Lab (Fine-Tuning)"** tab functional. The application is unable to find the `Trainer` and `TrainerArgs` classes from the Coqui TTS library because the import path in the script is incorrect for the installed version.

This issue needs to be fixed manually.

## The Problem

In the file `app.py`, on or around line 21, you will find the following line:

```python
from TTS.utils.trainer import Trainer, TrainerArgs
```

This line causes a `ModuleNotFoundError` because the `Trainer` class is not located at that path.

## How to Fix It

You need to find the correct location of the `Trainer` class within your virtual environment and update this import statement.

1.  **Explore the library folder**: Navigate to the site-packages directory of your virtual environment, which is located at:
    `C:\Dev\Audio\Tools\VoiceMasterSuite\venv-tts\Lib\site-packages\TTS\`

2.  **Search for `trainer`**: Look for a file or folder related to `trainer`. The class is likely located in a file named `trainer.py` or within a `trainer` sub-package. 

3.  **Update the import statement**: Once you find the correct location, change the import statement in `app.py`. For example, if you find it in `TTS/core/trainer.py`, the new import might be:
    ```python
    from TTS.core.trainer import Trainer, TrainerArgs
    ```
    (This is just an example, the actual path may be different).

Once this line is corrected, the "Voice Lab" tab should become fully functional.
