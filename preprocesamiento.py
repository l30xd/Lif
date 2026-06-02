import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tqdm import tqdm


SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def get_classes(data_root: Path):
    return sorted([path.name for path in data_root.iterdir() if path.is_dir()])


def build_dataframe(data_root: Path) -> pd.DataFrame:
    records = []
    classes = get_classes(data_root)

    for cls_name in tqdm(classes, desc="Leyendo clases"):
        cls_path = data_root / cls_name
        imgs = list(cls_path.glob('*.jpg')) + list(cls_path.glob('*.JPG')) + list(cls_path.glob('*.png'))
        for img_path in imgs:
            parts = cls_name.split('___')
            cultivo = parts[0].replace('_', ' ')
            condicion = parts[1].replace('_', ' ') if len(parts) > 1 else 'healthy'
            es_sana = 'healthy' in cls_name.lower()
            records.append({
                'path': str(img_path),
                'clase': cls_name,
                'cultivo': cultivo,
                'condicion': condicion,
                'sana': es_sana,
            })

    df = pd.DataFrame(records)
    return df


def sharpness(image_path: str) -> float:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    return float(cv2.Laplacian(img, cv2.CV_64F).var()) if img is not None else 0.0


def save_class_distribution(df: pd.DataFrame, out_dir: Path):
    counts = df['clase'].value_counts().sort_values(ascending=True)
    colors = ['#1D9E75' if 'healthy' in c else '#EF9F27' for c in counts.index]

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(counts.index, counts.values, color=colors, edgecolor='white', height=0.75)
    ax.axvline(counts.mean(), color='#E24B4A', linestyle='--', label=f'Media: {int(counts.mean())}')
    ax.set_xlabel('Número de imágenes')
    ax.set_title('Distribución de clases — PlantVillage (38 clases)', fontsize=13)
    patch1 = mpatches.Patch(color='#1D9E75', label='Hoja sana')
    patch2 = mpatches.Patch(color='#EF9F27', label='Enfermedad/Plaga')
    ax.legend(handles=[patch1, patch2, plt.Line2D([0], [0], color='#E24B4A', linestyle='--', label=f'Media: {int(counts.mean())}')])
    plt.tight_layout()
    fig.savefig(out_dir / 'distribucion_clases.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_cultivo_distribution(df: pd.DataFrame, out_dir: Path):
    cultivo_counts = df.groupby(['cultivo', 'sana']).size().unstack(fill_value=0)
    cultivo_counts.columns = ['Enferma', 'Sana']

    fig, ax = plt.subplots(figsize=(12, 5))
    cultivo_counts.plot(kind='bar', stacked=True, color=['#EF9F27', '#1D9E75'], ax=ax, edgecolor='white')
    ax.set_ylabel('Imágenes')
    ax.set_title('Imágenes por cultivo — sanas vs enfermas')
    plt.xticks(rotation=40, ha='right', fontsize=9)
    plt.tight_layout()
    fig.savefig(out_dir / 'distribucion_cultivos.png', dpi=150)
    plt.close(fig)


def save_sharpness_plot(df: pd.DataFrame, out_dir: Path, sample_size: int = 600, threshold: float = 80.0):
    sample = df.sample(min(sample_size, len(df)), random_state=SEED).copy()
    sample['nitidez'] = sample['path'].apply(sharpness)

    fig, ax = plt.subplots(figsize=(8, 3))
    sample['nitidez'].hist(bins=40, color='#1D9E75', edgecolor='white', ax=ax)
    ax.axvline(threshold, color='#E24B4A', linestyle='--', label=f'Umbral corte ({threshold})')
    ax.set_xlabel('Varianza Laplaciana')
    ax.set_title('Distribución de nitidez')
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / 'nitidez.png', dpi=150)
    plt.close(fig)

    borrosas = sample[sample['nitidez'] < threshold]
    return sample, borrosas


def save_sample_images(df: pd.DataFrame, classes: list[str], out_dir: Path, sample_count: int = 15):
    sample_classes = random.sample(classes, min(sample_count, len(classes)))
    fig, axes = plt.subplots(3, 5, figsize=(14, 8))

    for ax, cls in zip(axes.flatten(), sample_classes):
        imgs = list((Path(df.loc[df['clase'] == cls, 'path'].iloc[0]).parent).glob('*.jpg'))
        if imgs:
            img = Image.open(random.choice(imgs)).resize((112, 112))
            ax.imshow(img)
        nombre = cls.replace('___', '\n').replace('_', ' ')
        color_titulo = '#085041' if 'healthy' in cls else '#633806'
        ax.set_title(nombre, fontsize=7, color=color_titulo)
        ax.axis('off')

    plt.suptitle('Muestra de imágenes — PlantVillage', fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / 'muestra_clases.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def export_metadata(df: pd.DataFrame, classes: list[str], out_dir: Path):
    meta = {
        'dataset': 'PlantVillage',
        'fuente_kaggle': 'abdallahalidev/plantvillage-dataset',
        'total_imagenes': len(df),
        'num_clases': df['clase'].nunique(),
        'num_cultivos': df['cultivo'].nunique(),
        'sanas': int(df['sana'].sum()),
        'enfermas': int((~df['sana']).sum()),
        'clases': classes,
        'imagenes_por_clase': df['clase'].value_counts().to_dict(),
    }
    with open(out_dir / 'dataset_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Preprocesamiento PlantVillage')
    parser.add_argument('--data-root', type=Path, default=Path('./plantvillage dataset/color'), help='Raíz del dataset PlantVillage')
    parser.add_argument('--out-dir', type=Path, default=Path('outputs'), help='Carpeta de salida para plots y metadatos')
    parser.add_argument('--no-plots', action='store_true', help='No generar gráficos')
    parser.add_argument('--sample-size', type=int, default=600, help='Tamaño de muestra para el control de nitidez')
    parser.add_argument('--sharpness-threshold', type=float, default=80.0, help='Umbral de nitidez para imágenes borrosas')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'Cargando datos desde: {data_root}')
    df = build_dataframe(data_root)
    classes = sorted(df['clase'].unique())

    print(f'Total imágenes: {len(df):,}')
    print(f'Clases: {len(classes)}')
    print(f'Cultivos: {df["cultivo"].nunique()}')
    print(f'Hojas sanas: {int(df["sana"].sum()):,}')
    print(f'Con enfermedad: {int((~df["sana"]).sum()):,}')

    meta = export_metadata(df, classes, out_dir)
    print(f'Metadatos guardados en: {out_dir / "dataset_metadata.json"}')

    if not args.no_plots:
        save_class_distribution(df, out_dir)
        save_cultivo_distribution(df, out_dir)
        _, borrosas = save_sharpness_plot(df, out_dir, sample_size=args.sample_size, threshold=args.sharpness_threshold)
        save_sample_images(df, classes, out_dir)
        print(f'Se generaron gráficos en: {out_dir}')
        print(f'Imágenes borrosas en la muestra: {len(borrosas)} ({len(borrosas)/min(args.sample_size, len(df))*100:.1f}%)')

    print('Preprocesamiento completado.')


if __name__ == '__main__':
    main()
