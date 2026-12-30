"""Comando: python -m reparto <resultados> [--orden 2 3] ... genera las distribuciones por unidad (ver distribuciones)."""
import sys

from .distribuciones import main

sys.exit(main())
