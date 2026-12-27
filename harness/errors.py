"""Ошибки, которые `cli` и `reel` превращают в сообщение и код выхода вместо трассировки."""

from __future__ import annotations

import subprocess

import yaml

from harness import assemble, audio, cut, inserts, probe, qa, request, transcribe

PIPELINE_ERRORS = (
    OSError,
    probe.ProbeError,
    audio.FfmpegError,
    assemble.AssembleError,
    cut.CutError,
    request.RequestError,
    transcribe.TranscribeError,
    qa.QaError,
    inserts.InsertsError,
    subprocess.TimeoutExpired,
    yaml.YAMLError,
    RuntimeError,
)

# Замер образца: плохой JSON, нет ключа, не тот тип — один образец не должен ронять прогон.
SAMPLE_ERRORS = (*PIPELINE_ERRORS, ValueError, KeyError, TypeError)
