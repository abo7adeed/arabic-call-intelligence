"""The VAD must not depend on anything beyond numpy."""
import inspect

import app.audio.vad as vad


def test_vad_module_imports_are_minimal():
    source = inspect.getsource(vad)
    for banned in ("webrtcvad", "torch", "librosa", "scipy"):
        assert banned not in source
