#!/usr/bin/env python3
"""
Lif IA — Pipeline Completo: Preprocesamiento → Entrenamiento
Ejecuta: python full_pipeline.py [--data-root RUTA]
"""

import subprocess
import sys
from pathlib import Path


def run_step(script: str, description: str, args: list = None) -> bool:
    print("\n" + "=" * 60)
    print(f"  {description}")
    print("=" * 60)
    try:
        cmd = [sys.executable, script]
        if args:
            cmd.extend(args)
        result = subprocess.run(
            cmd,
            check=True,
            cwd=Path(__file__).parent
        )
        print(f" {description} — Completado")
        return True
    except subprocess.CalledProcessError as e:
        print(f" {description} — Error: {e}")
        return False
    except Exception as e:
        print(f" Error inesperado: {e}")
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline Lif IA")
    parser.add_argument("--data-root", type=str, default="./plantvillage dataset/color",
                        help="Ruta al dataset PlantVillage")
    args = parser.parse_args()

    print("\n🌿 Lif IA — Pipeline Completo")
    print(f"Dataset: {args.data_root}")
    print("=" * 60)

    steps = [
        ("preprocesamiento.py", "Fase 1: Preprocesamiento de Dataset",
         ["--data-root", args.data_root]),
        ("train_model.py", "Fase 2: Entrenamiento CNN MobileNetV2",
         None),
    ]

    completed = []
    for script, desc, script_args in steps:
        if run_step(script, desc, script_args):
            completed.append(script)
        else:
            print(f"\n  Deteniendo pipeline en: {desc}")
            break

    print("\n" + "=" * 60)
    print(" Resumen")
    print("=" * 60)
    print(f"Completados: {len(completed)} de {len(steps)}")
    for s in completed:
        print(f"  ✅ {s}")

    if len(completed) == len(steps):
        print("\n Pipeline completado exitosamente!")
        print("\nResultados:")
        print("  • model/agriscan_mobilenetv2.h5  ← modelo entrenado")
        print("  • model/class_names.json         ← clases")
        print("  • model/{accuracy,loss}_curve.png ← gráficas de entrenamiento")
        print("  • outputs/*                       ← análisis preprocesamiento")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
