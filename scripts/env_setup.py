#!/usr/bin/env python3
"""
scripts/env_setup.py
--------------------
Centralizes BLAS/OpenMP and OpenCV thread configuration so numerical thread
limits are applied consistently in a single place rather than duplicated
across multiple modules.
"""

from __future__ import annotations

import os

_CONFIGURED = False


def configure_runtime_threads() -> None:
    """Limits BLAS/OpenMP/OpenCV worker threads to avoid CPU oversubscription across multi-bot runs."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass

    _CONFIGURED = True
