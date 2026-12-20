"""Compression techniques (Phases 2-4).

Will contain quantization, pruning, knowledge distillation and fine-tuning.
Each module stays independent of the evaluation code so that measurement is
never entangled with the transformation being measured.
"""

from __future__ import annotations
