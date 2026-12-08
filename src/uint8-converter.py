from pathlib import Path
import cv2
import numpy as np

# Caminho raiz do projeto ("Trabalho PDI"), resolvido automaticamente a partir de src/main.py
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
DIR_ORIGINAL = RAIZ_PROJETO / "data" / "Original"
DIR_PADRONIZADO = RAIZ_PROJETO / "data" / "uint8"

CLASSES = ["el-nino", "la-nina", "neutro"]
EXTENSOES_VALIDAS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# Resolução final padronizada (largura, altura) — ex.: (640, 360) ou (512, 512)
RESOLUCAO_PADRAO = (640, 360)

# Recorte proporcional (y_inicio, y_fim, x_inicio, x_fim) aplicado igualmente a todas as imagens.
# Para os frames 3840x2160 da NASA SVS com barra temporal embaixo, 0.0 a 0.72 mantém apenas o mapa-múndi.
# Se suas imagens já estiverem sem barra/legenda, use (0.0, 1.0, 0.0, 1.0).
RECORTE_RELATIVO = (0.0, 0.72, 0.0, 1.0)


def _garantir_uint8_3_canais(img: np.ndarray) -> np.ndarray:
    """Converte qualquer imagem (cinza, RGBA, 16-bit ou float) para BGR uint8 com 3 canais."""
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            max_val = float(img.max()) if img.size > 0 else 1.0
            escala = 255.0 if max_val <= 1.0 else 1.0
            img = np.clip(img * escala, 0, 255).astype(np.uint8)
        elif img.dtype == np.uint16:
            img = (img / 257.0).round().astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.shape[2] > 3:
        img = img[:, :, :3]

    return img


def preparar_base_uint8(
    dir_original: Path = DIR_ORIGINAL,
    dir_destino: Path = DIR_PADRONIZADO,
    resolucao: tuple[int, int] = RESOLUCAO_PADRAO,
    recorte_relativo: tuple[float, float, float, float] = RECORTE_RELATIVO,
) -> None:
    """
    Lê as imagens de data/Original, padroniza (uint8, 3 canais, recorte e tamanho fixo)
    e salva em data/uint8 sem modificar nem excluir os arquivos originais.
    """
    y0_rel, y1_rel, x0_rel, x1_rel = recorte_relativo
    total_salvas = 0

    for classe in CLASSES:
        pasta_in = dir_original / classe
        pasta_out = dir_destino / classe
        pasta_out.mkdir(parents=True, exist_ok=True)

        if not pasta_in.exists():
            raise FileNotFoundError(f"Pasta não encontrada: {pasta_in}")

        arquivos = sorted(
            arq for arq in pasta_in.iterdir()
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS
        )

        for arq in arquivos:
            # cv2.imread lê em BGR por padrão; IMREAD_UNCHANGED preserva canais/bit-depth originais
            img = cv2.imread(str(arq), cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"[AVISO] Não foi possível ler: {arq.name}")
                continue

            img = _garantir_uint8_3_canais(img)

            # Aplica recorte idêntico em todas as imagens
            h, w = img.shape[:2]
            y0, y1 = int(round(h * y0_rel)), int(round(h * y1_rel))
            x0, x1 = int(round(w * x0_rel)), int(round(w * x1_rel))
            img = img[y0:y1, x0:x1]

            # Redimensiona para a resolução fixa (INTER_AREA reduz bem imagens grandes como 3840x2160)
            img = cv2.resize(img, resolucao, interpolation=cv2.INTER_AREA)

            # Salva como PNG sem perdas em data/uint8/<classe>/ (mantendo o original intacto)
            destino_arq = pasta_out / f"{arq.stem}.png"
            cv2.imwrite(str(destino_arq), img)
            total_salvas += 1

        print(f"Classe '{classe}': {len(arquivos)} imagens processadas -> {pasta_out}")

    print(f"\nConcluído! {total_salvas} imagens padronizadas salvas em: {dir_destino}")


def carregar_base(dir_base: Path = DIR_PADRONIZADO) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Carrega as imagens já padronizadas (RGB uint8) para o início da pipeline.
    Retorna:
        X: array numpy de shape (N, H, W, 3) e dtype uint8 (em RGB)
        y: array numpy de shape (N,) com os índices das classes (0, 1, 2)
        nomes_classes: lista com os nomes das classes
    """
    imagens = []
    rotulos = []

    for idx, classe in enumerate(CLASSES):
        pasta = dir_base / classe
        arquivos = sorted(
            arq for arq in pasta.iterdir()
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS
        )
        for arq in arquivos:
            img_bgr = cv2.imread(str(arq), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            imagens.append(img_rgb)
            rotulos.append(idx)

    X = np.array(imagens, dtype=np.uint8)
    y = np.array(rotulos, dtype=np.int64)
    return X, y, CLASSES


if __name__ == "__main__":
    # Gera/atualiza data/uint8 a partir de data/Original
    preparar_base_uint8()

    # Carrega a base pronta para a etapa de ruído 
    X_orig, y, classes = carregar_base()
    print(f"Base carregada: X.shape={X_orig.shape}, dtype={X_orig.dtype}, classes={classes}")