"""
Pipeline de Classificação de Imagens - ECOI24 (Computação Gráfica e PDI)
Tema: El Niño, La Niña e Neutro

Bibliotecas necessárias:
    pip install numpy opencv-python scikit-image scikit-learn matplotlib joblib

Como executar (a partir da raiz "Trabalho PDI" ou da pasta "src"):
    python src/main.py
"""

from pathlib import Path
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ==============================================================================
# CONFIGURAÇÕES GERAIS E CAMINHOS
# ==============================================================================
RANDOM_STATE = 42
RAIZ_PROJETO = Path(__file__).resolve().parent.parent

DIR_ORIGINAL = RAIZ_PROJETO / "data" / "Original"
DIR_PADRONIZADO = RAIZ_PROJETO / "data" / "uint8"
DIR_SAIDAS = RAIZ_PROJETO / "docs" / "Imagens" / "pipeline_out"
DIR_MODELOS = RAIZ_PROJETO / "models"

CLASSES = ["el-nino", "la-nina", "neutro"]
EXTENSOES_VALIDAS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# Resolução padronizada (largura, altura) e recorte proporcional (y0, y1, x0, x1)
# Use (0.0, 0.72, 0.0, 1.0) para remover barra/gráfico inferior em frames 3840x2160
# ou (0.0, 1.0, 0.0, 1.0) caso a imagem já não tenha faixa inferior.
RESOLUCAO_PADRAO = (640, 360)
RECORTE_RELATIVO = (0.0, 0.72, 0.0, 1.0)

# Parâmetro do ruído speckle multiplicativo (escala [0, 1])
SPECKLE_SIGMA = 0.15


def _garantir_uint8_3_canais(img: np.ndarray) -> np.ndarray:
    """Converte imagens (cinza, RGBA, 16-bit ou float) para BGR uint8 com 3 canais."""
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


def _padronizar_imagem_unica(
    caminho: Path,
    resolucao: tuple[int, int] = RESOLUCAO_PADRAO,
    recorte_relativo: tuple[float, float, float, float] = RECORTE_RELATIVO,
) -> np.ndarray:
    """Lê uma imagem, converte para RGB uint8 (3 canais), recorta e redimensiona."""
    img_bgr = cv2.imread(str(caminho), cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {caminho}")

    img_bgr = _garantir_uint8_3_canais(img_bgr)
    h, w = img_bgr.shape[:2]
    y0_rel, y1_rel, x0_rel, x1_rel = recorte_relativo
    y0, y1 = int(round(h * y0_rel)), int(round(h * y1_rel))
    x0, x1 = int(round(w * x0_rel)), int(round(w * x1_rel))
    img_bgr = img_bgr[y0:y1, x0:x1]

    img_bgr = cv2.resize(img_bgr, resolucao, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preparar_base_uint8(
    dir_original: Path = DIR_ORIGINAL,
    dir_destino: Path = DIR_PADRONIZADO,
    resolucao: tuple[int, int] = RESOLUCAO_PADRAO,
    recorte_relativo: tuple[float, float, float, float] = RECORTE_RELATIVO,
) -> None:
    """Padroniza imagens de data/Original em data/uint8 sem apagar nem alterar originais."""
    total = 0
    for classe in CLASSES:
        pasta_in = dir_original / classe
        pasta_out = dir_destino / classe
        pasta_out.mkdir(parents=True, exist_ok=True)

        if not pasta_in.exists():
            raise FileNotFoundError(f"Pasta original não encontrada: {pasta_in}")

        arquivos = sorted(
            arq for arq in pasta_in.iterdir()
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS
        )
        for arq in arquivos:
            img_rgb = _padronizar_imagem_unica(arq, resolucao, recorte_relativo)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(pasta_out / f"{arq.stem}.png"), img_bgr)
            total += 1

    print(f"[Base] {total} imagens padronizadas em '{dir_destino}' (originais preservadas).")


def carregar_base(
    dir_base: Path = DIR_PADRONIZADO,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Carrega imagens padronizadas em RGB uint8 (N, H, W, 3) e seus rótulos."""
    imagens, rotulos = [], []
    for idx, classe in enumerate(CLASSES):
        pasta = dir_base / classe
        arquivos = sorted(
            arq for arq in pasta.iterdir()
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS
        )
        for arq in arquivos:
            img_bgr = cv2.imread(str(arq), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                imagens.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                rotulos.append(idx)

    X = np.array(imagens, dtype=np.uint8)
    y = np.array(rotulos, dtype=np.int64)
    return X, y, CLASSES


def aplicar_ruido(
    X_orig: np.ndarray, sigma: float = SPECKLE_SIGMA, seed: int = RANDOM_STATE
) -> np.ndarray:
    """Aplica ruído speckle multiplicativo a todas as imagens da base."""
    rng = np.random.default_rng(seed)
    img_float = X_orig.astype(np.float32) / 255.0
    ruido = rng.normal(loc=0.0, scale=sigma, size=img_float.shape)
    X_ruido = np.clip((img_float + img_float * ruido) * 255.0, 0, 255).astype(np.uint8)
    return X_ruido


def _filtrar_imagem_unica(img_rgb: np.ndarray, nome_filtro: str) -> np.ndarray:
    """Aplica um único filtro a uma imagem RGB uint8."""
    if nome_filtro == "Média 3x3":
        return cv2.blur(img_rgb, (3, 3))
    if nome_filtro == "Non-Local Means":
        return cv2.fastNlMeansDenoisingColored(
            img_rgb, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21
        )
    if nome_filtro == "Difusão anisotrópica":
        # Suavização iterativa edge-aware via filtro bilateral/gradiente
        img_f = img_rgb.astype(np.float32)
        atual = img_f.copy()
        for _ in range(8):
            atual = cv2.bilateralFilter(atual, d=5, sigmaColor=25.0, sigmaSpace=5.0)
        return np.clip(atual, 0, 255).astype(np.uint8)
    raise ValueError(f"Filtro desconhecido: {nome_filtro}")


def aplicar_filtros(X_ruido: np.ndarray) -> dict[str, np.ndarray]:
    """Aplica 3 filtros às imagens com ruído."""
    nomes = ["Média 3x3", "Non-Local Means", "Difusão anisotrópica"]
    resultados = {nome: np.empty_like(X_ruido) for nome in nomes}
    for nome in nomes:
        for i, img in enumerate(X_ruido):
            resultados[nome][i] = _filtrar_imagem_unica(img, nome)
    return resultados


def calcular_metricas(
    X_orig: np.ndarray, filtros_dict: dict[str, np.ndarray]
) -> tuple[dict[str, dict[str, tuple[float, float]]], str]:
    """Calcula MSE, PSNR e SSIM em relação a X_orig e escolhe o melhor filtro por SSIM."""
    resumo = {}
    melhor_filtro = None
    melhor_ssim = -1.0

    print("\n=== Métricas de Filtragem (média ± desvio-padrão) ===")
    for nome, X_filt in filtros_dict.items():
        mses, psnrs, ssims = [], [], []
        for orig, filt in zip(X_orig, X_filt):
            mses.append(mean_squared_error(orig, filt))
            psnrs.append(peak_signal_noise_ratio(orig, filt, data_range=255))
            ssims.append(structural_similarity(orig, filt, data_range=255, channel_axis=-1))

        mse_m, mse_s = float(np.mean(mses)), float(np.std(mses))
        psnr_m, psnr_s = float(np.mean(psnrs)), float(np.std(psnrs))
        ssim_m, ssim_s = float(np.mean(ssims)), float(np.std(ssims))

        resumo[nome] = {
            "MSE": (mse_m, mse_s),
            "PSNR": (psnr_m, psnr_s),
            "SSIM": (ssim_m, ssim_s),
        }
        print(
            f"{nome:22s} | MSE: {mse_m:7.2f} ± {mse_s:5.2f} | "
            f"PSNR: {psnr_m:5.2f} ± {psnr_s:4.2f} dB | "
            f"SSIM: {ssim_m:.4f} ± {ssim_s:.4f}"
        )

        if ssim_m > melhor_ssim:
            melhor_ssim = ssim_m
            melhor_filtro = nome

    print(f"Filtro escolhido (critério SSIM): {melhor_filtro}")
    return resumo, melhor_filtro


def _extrair_hog_imagem(img_rgb: np.ndarray) -> np.ndarray:
    """Extrai descritor HOG de tamanho fixo a partir de imagem RGB."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    return feat.astype(np.float64)


def _extrair_lbp_imagem(img_rgb: np.ndarray) -> np.ndarray:
    """Extrai histograma normalizado de LBP uniforme a partir de imagem RGB."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    p, r = 8, 2
    lbp = local_binary_pattern(gray, P=p, R=r, method="uniform")
    n_bins = p + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float64)


def extrair_descritores(
    X_imgs: np.ndarray, tipo_descritor: str
) -> np.ndarray:
    """Extrai matriz de características (N, D) para o descritor escolhido ('HOG' ou 'LBP')."""
    if tipo_descritor == "HOG":
        feats = [_extrair_hog_imagem(img) for img in X_imgs]
    elif tipo_descritor == "LBP":
        feats = [_extrair_lbp_imagem(img) for img in X_imgs]
    else:
        raise ValueError(f"Descritor não suportado: {tipo_descritor}")
    return np.vstack(feats)


def _avaliar_combinacao(
    X_feat: np.ndarray,
    y: np.ndarray,
    nome_classificador: str,
    mostrar_detalhes: bool = True,
) -> tuple[float, StandardScaler, object]:
    """Divide estratificadamente (70/30), ajusta scaler só no treino e avalia no teste."""
    X_train, X_test, y_train, y_test = train_test_split(
        X_feat,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    if nome_classificador == "SVM":
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)
    elif nome_classificador == "Naive Bayes":
        clf = GaussianNB()
    else:
        raise ValueError(f"Classificador não suportado: {nome_classificador}")

    clf.fit(X_train_sc, y_train)
    y_pred = clf.predict(X_test_sc)

    acc = float(accuracy_score(y_test, y_pred))
    if mostrar_detalhes:
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        print(f"\n--- {nome_classificador} ---")
        print(f"Acurácia: {acc:.4f} | Precisão: {prec:.4f} | Revocação: {rec:.4f} | F1: {f1:.4f}")
        print("Matriz de confusão:\n", cm)
        print(classification_report(y_test, y_pred, target_names=CLASSES, zero_division=0))

    return acc, scaler, clf


def treinar_classificadores(
    X_filt: np.ndarray, y: np.ndarray
) -> tuple[dict[str, float], tuple[str, str], dict]:
    """Treina combinações de descritores e classificadores e guarda o melhor pacote."""
    descritores = ["HOG", "LBP"]
    classificadores = ["SVM", "Naive Bayes"]

    resultados_acc = {}
    pacotes_treinados = {}
    melhor_acc = -1.0
    melhor_comb = ("HOG", "SVM")

    for desc in descritores:
        X_desc = extrair_descritores(X_filt, desc)
        print(f"[Descritor {desc}] Shape da matriz: {X_desc.shape} (tamanho do vetor: {X_desc.shape[1]})")
        for clf_nome in classificadores:
            chave = f"{desc} + {clf_nome}"
            acc, scaler, clf = _avaliar_combinacao(X_desc, y, clf_nome, mostrar_detalhes=True)
            resultados_acc[chave] = acc
            pacotes_treinados[chave] = {
                "descritor": desc,
                "classificador_nome": clf_nome,
                "scaler": scaler,
                "modelo": clf,
                "classes": CLASSES,
                "resolucao": RESOLUCAO_PADRAO,
                "recorte": RECORTE_RELATIVO,
            }
            if acc > melhor_acc:
                melhor_acc = acc
                melhor_comb = (desc, clf_nome)

    return resultados_acc, melhor_comb, pacotes_treinados


def plotar_acuracia(resultados_acc: dict[str, float], arquivo_saida: Path) -> None:
    """Gera gráfico de barras comparando a acurácia de cada combinação."""
    arquivo_saida.parent.mkdir(parents=True, exist_ok=True)
    labels = list(resultados_acc.keys())
    valores = [resultados_acc[k] for k in labels]

    plt.figure(figsize=(8, 4.5))
    barras = plt.bar(labels, valores)
    plt.title("Acurácia no Conjunto de Teste por Combinação de Descritor e Classificador")
    plt.xlabel("Combinação (Descritor + Classificador)")
    plt.ylabel("Acurácia")
    plt.ylim(0.0, 1.08)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    for barra, val in zip(barras, valores):
        plt.text(
            barra.get_x() + barra.get_width() / 2,
            val + 0.02,
            f"{val:.2%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(str(arquivo_saida), dpi=200)
    plt.close()
    print(f"\n[Gráfico] Salvo em '{arquivo_saida}'.")


def analisar_impacto_ruido_e_filtragem(
    X_orig: np.ndarray,
    X_ruido: np.ndarray,
    X_filt_melhor: np.ndarray,
    y: np.ndarray,
    melhor_comb: tuple[str, str],
) -> None:
    """Secção 5: compara original sem ruído, com ruído sem filtro e com ruído + filtro escolhido."""
    desc_nome, clf_nome = melhor_comb
    print(f"\n=== Análise da Seção 5 ({desc_nome} + {clf_nome}) ===")

    cenarios = {
        "(a) Original (sem ruído)": X_orig,
        "(b) Com ruído (sem filtro)": X_ruido,
        "(c) Com ruído + filtro escolhido": X_filt_melhor,
    }
    for titulo, imgs in cenarios.items():
        feats = extrair_descritores(imgs, desc_nome)
        acc, _, _ = _avaliar_combinacao(feats, y, clf_nome, mostrar_detalhes=False)
        print(f"{titulo:35s} -> Acurácia: {acc:.4f}")


def classificar_imagem(caminho_imagem: str | Path, caminho_modelo: Path) -> str:
    """
    Classifica uma imagem nova (fora do treino/teste) usando exatamente as mesmas
    etapas e parâmetros usados no treino.
    """
    pacote = joblib.load(str(caminho_modelo))
    img_rgb = _padronizar_imagem_unica(
        Path(caminho_imagem),
        resolucao=pacote["resolucao"],
        recorte_relativo=pacote["recorte"],
    )
    img_filt = _filtrar_imagem_unica(img_rgb, pacote["filtro_escolhido"])
    feat = extrair_descritores(np.expand_dims(img_filt, axis=0), pacote["descritor"])
    feat_sc = pacote["scaler"].transform(feat)
    pred_idx = int(pacote["modelo"].predict(feat_sc)[0])
    return pacote["classes"][pred_idx]


def main() -> None:
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    DIR_SAIDAS.mkdir(parents=True, exist_ok=True)

    # 1. Base de dados: padroniza em data/uint8 (preservando data/Original) e carrega
    preparar_base_uint8()
    X_orig, y, _ = carregar_base()
    print(f"[Base carregada] shape={X_orig.shape}, dtype={X_orig.dtype}")

    # 2. Ruído speckle
    X_ruido = aplicar_ruido(X_orig, sigma=SPECKLE_SIGMA, seed=RANDOM_STATE)

    # 3. Filtragem e escolha do melhor filtro via MSE, PSNR e SSIM
    filtros_dict = aplicar_filtros(X_ruido)
    _, melhor_filtro = calcular_metricas(X_orig, filtros_dict)
    X_filt_melhor = filtros_dict[melhor_filtro]

    # Salva exemplos visuais (original, ruído e filtrada)
    cv2.imwrite(
        str(DIR_SAIDAS / "exemplo_comparacao.png"),
        cv2.cvtColor(
            np.hstack([X_orig[0], X_ruido[0], X_filt_melhor[0]]), cv2.COLOR_RGB2BGR
        ),
    )

    # 4. Extração de descritores, classificação e gráfico de acurácia
    resultados_acc, melhor_comb, pacotes = treinar_classificadores(X_filt_melhor, y)
    plotar_acuracia(resultados_acc, DIR_SAIDAS / "acuracia_combinacoes.png")

    # Guarda o melhor modelo + normalizador + metadados em disco
    chave_melhor = f"{melhor_comb[0]} + {melhor_comb[1]}"
    pacote_final = pacotes[chave_melhor]
    pacote_final["filtro_escolhido"] = melhor_filtro
    caminho_modelo = DIR_MODELOS / "melhor_pipeline.joblib"
    joblib.dump(pacote_final, str(caminho_modelo))
    print(f"[Modelo salvo] '{caminho_modelo}' ({chave_melhor}, filtro='{melhor_filtro}').")

    # 5. Análise do impacto do ruído e da filtragem
    analisar_impacto_ruido_e_filtragem(X_orig, X_ruido, X_filt_melhor, y, melhor_comb)

    # 6. Exemplo de classificação de imagem nova (coloque uma imagem fora da base em data_novas/)
    exemplo_nova = RAIZ_PROJETO / "data_novas" / "teste_novo.png"
    if exemplo_nova.exists():
        classe_prevista = classificar_imagem(exemplo_nova, caminho_modelo)
        print(f"\n[Imagem nova] '{exemplo_nova.name}' -> Classe prevista: {classe_prevista}")
    else:
        print(
            f"\n[Imagem nova] Coloque uma imagem fora da base em '{exemplo_nova}' "
            "para testar classificar_imagem()."
        )


if __name__ == "__main__":
    main()