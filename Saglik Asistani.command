#!/bin/bash
# Klasörün adı veya yeri değişse de çalışır
cd "$(dirname "$0")"
./venv/bin/python saglik_asistani.py
