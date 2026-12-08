"""
Pipeline de Classificação de Imagens - ECOI24 (Computação Gráfica e PDI)
Tema: El Niño, La Niña e Neutro

Bibliotecas necessárias:
    pip install numpy opencv-python scikit-image scikit-learn matplotlib joblib

Como executar (a partir da raiz "Trabalho PDI" ou da pasta "src"):
    python src/main.py
"""

from pathlib import Path
import re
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

# Semente fixa para manter divisões, ruído e modelos reproduzíveis
RANDOM_STATE = 42

# Caminhos resolvidos a partir da localização do arquivo para funcionar em qualquer diretório de execução
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
DIR_ORIGINAL = RAIZ_PROJETO / "data" / "Original"
DIR_PADRONIZADO = RAIZ_PROJETO / "data" / "uint8"
DIR_RESULTADOS = RAIZ_PROJETO / "data" / "resultados"
DIR_FILTROS_SALVOS = DIR_RESULTADOS / "filtros"
DIR_MODELOS = RAIZ_PROJETO / "models"
CAMINHO_MODELO_PADRAO = DIR_MODELOS / "melhor_pipeline.joblib"
CAMINHO_NOVA_PADRAO = RAIZ_PROJETO / "data_novas" / "teste_novo.png"

# Classes do problema e extensões aceitas na leitura da base
CLASSES = ["el-nino", "la-nina", "neutro"]
EXTENSOES_VALIDAS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# Dimensão final (largura, altura) e recorte relativo (y0, y1, x0, x1) aplicado a todas as imagens
RESOLUCAO_PADRAO = (640, 360)
RECORTE_RELATIVO = (0.0, 0.72, 0.0, 1.0)

# Intensidade do ruído speckle multiplicativo na escala normalizada [0, 1]
SPECKLE_SIGMA = 0.15


def _slug_filtro(nome_filtro: str) -> str:
    # Remove caracteres especiais para criar nomes de subpastas seguros
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", nome_filtro.strip().lower())
    return slug.strip("_")


def _garantir_uint8_3_canais(img: np.ndarray) -> np.ndarray:
    # Normaliza profundidade de bits e tipos numéricos para uint8 de 8 bits
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            max_val = float(img.max()) if img.size > 0 else 1.0
            escala = 255.0 if max_val <= 1.0 else 1.0
            img = np.clip(img * escala, 0, 255).astype(np.uint8)
        elif img.dtype == np.uint16:
            img = (img / 257.0).round().astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)

    # Padroniza para exatamente 3 canais em formato BGR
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
    # Lê a imagem preservando canais originais e aplica conversão, recorte e redimensionamento
    img_bgr = cv2.imread(str(caminho), cv2.IMREAD_UNCHANGED)
    if img_bgr is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {caminho}")

    img_bgr = _garantir_uint8_3_canais(img_bgr)
    h, w = img_bgr.shape[:2]
    y0_rel, y1_rel, x0_rel, x1_rel = recorte_relativo
    y0, y1 = int(round(h * y0_rel)), int(round(h * y1_rel))
    x0, x1 = int(round(w * x0_rel)), int(round(w * x1_rel))
    img_bgr = img_bgr[y0:y1, x0:x1]

    # INTER_AREA evita serrilhado ao reduzir imagens de alta resolução
    img_bgr = cv2.resize(img_bgr, resolucao, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preparar_base_uint8(
    dir_original: Path = DIR_ORIGINAL,
    dir_destino: Path = DIR_PADRONIZADO,
    resolucao: tuple[int, int] = RESOLUCAO_PADRAO,
    recorte_relativo: tuple[float, float, float, float] = RECORTE_RELATIVO,
) -> None:
    # Gera cópias padronizadas em PNG sem alterar nem remover os arquivos originais
    total = 0
    for classe in CLASSES:
        pasta_in = dir_original / classe
        pasta_out = dir_destino / classe
        pasta_out.mkdir(parents=True, exist_ok=True)

        if not pasta_in.exists():
            raise FileNotFoundError(f"Pasta original não encontrada: {pasta_in}")

        arquivos = sorted(
            arq
            for arq in pasta_in.iterdir()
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
) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[str, str]]]:
    # Garante que a pasta padronizada exista antes da leitura
    if not dir_base.exists():
        preparar_base_uint8()

    # Carrega todas as imagens padronizadas em RGB uint8 junto com rótulos e nomes de arquivo
    imagens, rotulos, metadados = [], [], []
    for idx, classe in enumerate(CLASSES):
        pasta = dir_base / classe
        if not pasta.exists():
            raise FileNotFoundError(f"Pasta da classe não encontrada: {pasta}")

        arquivos = sorted(
            arq
            for arq in pasta.iterdir()
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS
        )
        for arq in arquivos:
            img_bgr = cv2.imread(str(arq), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                imagens.append(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
                rotulos.append(idx)
                metadados.append((classe, arq.stem))

    X = np.array(imagens, dtype=np.uint8)
    y = np.array(rotulos, dtype=np.int64)
    return X, y, CLASSES, metadados


def aplicar_ruido(
    X_orig: np.ndarray, sigma: float = SPECKLE_SIGMA, seed: int = RANDOM_STATE
) -> np.ndarray:
    # Aplica ruído multiplicativo I * (1 + n), com n ~ N(0, sigma^2), mantendo a referência intacta
    rng = np.random.default_rng(seed)
    img_float = X_orig.astype(np.float32) / 255.0
    ruido = rng.normal(loc=0.0, scale=sigma, size=img_float.shape)
    X_ruido = np.clip((img_float + img_float * ruido) * 255.0, 0, 255).astype(np.uint8)
    return X_ruido


def _filtrar_imagem_unica(img_rgb: np.ndarray, nome_filtro: str) -> np.ndarray:
    # Filtro linear de média local com janela 3x3
    if nome_filtro == "Média 3x3":
        return cv2.blur(img_rgb, (3, 3))

    # Filtro Non-Local Means baseado na similaridade de vizinhanças
    if nome_filtro == "Non-Local Means":
        return cv2.fastNlMeansDenoisingColored(
            img_rgb, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21
        )

    # Suavização iterativa preservando bordas por similaridade de intensidade e espaço
    if nome_filtro == "Difusão anisotrópica":
        img_f = img_rgb.astype(np.float32)
        atual = img_f.copy()
        for _ in range(8):
            atual = cv2.bilateralFilter(atual, d=5, sigmaColor=25.0, sigmaSpace=5.0)
        return np.clip(atual, 0, 255).astype(np.uint8)

    raise ValueError(f"Filtro desconhecido: {nome_filtro}")


def aplicar_filtros(X_ruido: np.ndarray) -> dict[str, np.ndarray]:
    # Executa cada filtro candidato sobre todo o conjunto de imagens ruidosas
    nomes = ["Média 3x3", "Non-Local Means", "Difusão anisotrópica"]
    resultados = {nome: np.empty_like(X_ruido) for nome in nomes}
    for nome in nomes:
        for i, img in enumerate(X_ruido):
            resultados[nome][i] = _filtrar_imagem_unica(img, nome)
    return resultados


def salvar_imagens_filtradas(
    filtros_dict: dict[str, np.ndarray],
    metadados: list[tuple[str, str]],
    dir_destino: Path = DIR_FILTROS_SALVOS,
) -> None:
    # Salva as saídas de todos os filtros organizadas por nome do filtro e classe
    for nome_filtro, X_filt in filtros_dict.items():
        pasta_filtro = dir_destino / _slug_filtro(nome_filtro)
        for i, img_rgb in enumerate(X_filt):
            classe, stem = metadados[i]
            pasta_classe = pasta_filtro / classe
            pasta_classe.mkdir(parents=True, exist_ok=True)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(pasta_classe / f"{stem}.png"), img_bgr)

    print(f"[Filtros] Imagens dos 3 filtros salvas em '{dir_destino}'.")


def calcular_metricas(
    X_orig: np.ndarray, filtros_dict: dict[str, np.ndarray]
) -> tuple[dict[str, dict[str, tuple[float, float]]], str, list[str]]:
    # Compara cada imagem filtrada com a original sem ruído e seleciona o maior SSIM médio
    resumo = {}
    linhas_log = ["Métricas de Filtragem (média ± desvio-padrão)"]
    melhor_filtro = None
    melhor_ssim = -1.0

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
        linha = (
            f"{nome:22s} | MSE: {mse_m:7.2f} ± {mse_s:5.2f} | "
            f"PSNR: {psnr_m:5.2f} ± {psnr_s:4.2f} dB | "
            f"SSIM: {ssim_m:.4f} ± {ssim_s:.4f}"
        )
        print(linha)
        linhas_log.append(linha)

        if ssim_m > melhor_ssim:
            melhor_ssim = ssim_m
            melhor_filtro = nome

    linha_escolhido = f"Filtro escolhido (critério SSIM): {melhor_filtro}"
    print(linha_escolhido)
    linhas_log.append(linha_escolhido)
    return resumo, melhor_filtro, linhas_log


def _extrair_hog_imagem(img_rgb: np.ndarray) -> np.ndarray:
    # Calcula o descritor HOG em escala de cinza com vetor de dimensão fixa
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
    # Calcula histograma normalizado de padrões locais binários uniformes (P=8, R=2)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    p, r = 8, 2
    lbp = local_binary_pattern(gray, P=p, R=r, method="uniform")
    n_bins = p + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype(np.float64)


def extrair_descritores(X_imgs: np.ndarray, tipo_descritor: str) -> np.ndarray:
    # Empilha os vetores de características de todas as imagens em uma matriz (N, D)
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
) -> tuple[float, StandardScaler, object, list[str]]:
    # Separa 70% treino e 30% teste mantendo a proporção das classes
    X_train, X_test, y_train, y_test = train_test_split(
        X_feat,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Ajusta a padronização apenas no conjunto de treino para evitar vazamento de dados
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
    linhas_detalhes = []
    if mostrar_detalhes:
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        rep = classification_report(y_test, y_pred, target_names=CLASSES, zero_division=0)

        linhas_detalhes = [
            f"\nClassificador: {nome_classificador}",
            f"Acurácia: {acc:.4f} | Precisão: {prec:.4f} | Revocação: {rec:.4f} | F1: {f1:.4f}",
            "Matriz de confusão:",
            str(cm),
            rep,
        ]
        print("\n".join(linhas_detalhes))

    return acc, scaler, clf, linhas_detalhes


def treinar_classificadores(
    X_filt: np.ndarray, y: np.ndarray
) -> tuple[dict[str, float], tuple[str, str], dict, list[str]]:
    # Avalia todas as combinações de descritores e classificadores e identifica a de maior acurácia
    descritores = ["HOG", "LBP"]
    classificadores = ["SVM", "Naive Bayes"]

    resultados_acc = {}
    pacotes_treinados = {}
    linhas_log = []
    melhor_acc = -1.0
    melhor_comb = ("HOG", "SVM")

    for desc in descritores:
        X_desc = extrair_descritores(X_filt, desc)
        info_desc = (
            f"[Descritor {desc}] Shape da matriz: {X_desc.shape} "
            f"(tamanho do vetor: {X_desc.shape[1]})"
        )
        print(info_desc)
        linhas_log.append(info_desc)

        for clf_nome in classificadores:
            chave = f"{desc} + {clf_nome}"
            acc, scaler, clf, detalhes = _avaliar_combinacao(
                X_desc, y, clf_nome, mostrar_detalhes=True
            )
            resultados_acc[chave] = acc
            linhas_log.append(f"[{chave}]")
            linhas_log.extend(detalhes)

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

    return resultados_acc, melhor_comb, pacotes_treinados, linhas_log


def plotar_acuracia(resultados_acc: dict[str, float], arquivo_saida: Path) -> None:
    # Gera gráfico de barras com rótulos de acurácia sobre cada barra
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
) -> list[str]:
    # Compara a melhor combinação em imagens originais, ruidosas sem filtro e ruidosas filtradas
    desc_nome, clf_nome = melhor_comb
    linhas_log = [f"\nAnálise comparativa de ruído e filtragem ({desc_nome} + {clf_nome})"]
    print(linhas_log[-1])

    cenarios = {
        "Original (sem ruído)": X_orig,
        "Com ruído (sem filtro)": X_ruido,
        "Com ruído + filtro escolhido": X_filt_melhor,
    }
    for titulo, imgs in cenarios.items():
        feats = extrair_descritores(imgs, desc_nome)
        acc, _, _, _ = _avaliar_combinacao(feats, y, clf_nome, mostrar_detalhes=False)
        linha = f"{titulo:35s} -> Acurácia: {acc:.4f}"
        print(linha)
        linhas_log.append(linha)

    return linhas_log


def classificar_imagem(
    caminho_imagem: str | Path, caminho_modelo: Path = CAMINHO_MODELO_PADRAO
) -> str:
    # Aplica exatamente as mesmas etapas e parâmetros salvos no treino a uma imagem externa
    if not caminho_modelo.exists():
        raise FileNotFoundError(
            f"Modelo treinado não encontrado em '{caminho_modelo}'. Execute o treino antes."
        )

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


def _preparar_diretorios_saida() -> None:
    # Garante a existência das pastas de modelos e resultados
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    DIR_FILTROS_SALVOS.mkdir(parents=True, exist_ok=True)


def executar_pipeline_completa() -> None:
    # Executa todas as etapas do trabalho em sequência e grava resultados e modelo
    _preparar_diretorios_saida()
    log_geral: list[str] = []

    preparar_base_uint8()
    X_orig, y, _, metadados = carregar_base()
    info_base = f"[Base carregada] shape={X_orig.shape}, dtype={X_orig.dtype}"
    print(info_base)
    log_geral.append(info_base)

    X_ruido = aplicar_ruido(X_orig, sigma=SPECKLE_SIGMA, seed=RANDOM_STATE)

    filtros_dict = aplicar_filtros(X_ruido)
    salvar_imagens_filtradas(filtros_dict, metadados, DIR_FILTROS_SALVOS)
    _, melhor_filtro, log_metricas = calcular_metricas(X_orig, filtros_dict)
    log_geral.extend(log_metricas)
    X_filt_melhor = filtros_dict[melhor_filtro]

    paineis = [X_orig[0], X_ruido[0]] + [
        filtros_dict[nome][0] for nome in ["Média 3x3", "Non-Local Means", "Difusão anisotrópica"]
    ]
    cv2.imwrite(
        str(DIR_RESULTADOS / "exemplo_comparacao.png"),
        cv2.cvtColor(np.hstack(paineis), cv2.COLOR_RGB2BGR),
    )

    resultados_acc, melhor_comb, pacotes, log_treino = treinar_classificadores(
        X_filt_melhor, y
    )
    log_geral.extend(log_treino)
    plotar_acuracia(resultados_acc, DIR_RESULTADOS / "acuracia_combinacoes.png")

    chave_melhor = f"{melhor_comb[0]} + {melhor_comb[1]}"
    pacote_final = pacotes[chave_melhor]
    pacote_final["filtro_escolhido"] = melhor_filtro
    joblib.dump(pacote_final, str(CAMINHO_MODELO_PADRAO))
    info_modelo = (
        f"\n[Modelo salvo] '{CAMINHO_MODELO_PADRAO}' "
        f"({chave_melhor}, filtro='{melhor_filtro}')."
    )
    print(info_modelo)
    log_geral.append(info_modelo)

    log_comparacao = analisar_impacto_ruido_e_filtragem(
        X_orig, X_ruido, X_filt_melhor, y, melhor_comb
    )
    log_geral.extend(log_comparacao)

    if CAMINHO_NOVA_PADRAO.exists():
        classe_prevista = classificar_imagem(CAMINHO_NOVA_PADRAO, CAMINHO_MODELO_PADRAO)
        info_nova = (
            f"\n[Imagem nova] '{CAMINHO_NOVA_PADRAO.name}' -> Classe prevista: {classe_prevista}"
        )
    else:
        info_nova = (
            f"\n[Imagem nova] Coloque uma imagem fora da base em '{CAMINHO_NOVA_PADRAO}' "
            "para testar classificar_imagem()."
        )
    print(info_nova)
    log_geral.append(info_nova)

    caminho_resumo = DIR_RESULTADOS / "resumo_resultados.txt"
    caminho_resumo.write_text("\n".join(log_geral), encoding="utf-8")
    print(f"[Resultados] Salvos em '{DIR_RESULTADOS}' (incluindo '{caminho_resumo.name}').")


def _executar_apenas_filtragem() -> None:
    # Roda somente ruído, aplicação dos três filtros e cálculo de MSE, PSNR e SSIM
    _preparar_diretorios_saida()
    X_orig, _, _, metadados = carregar_base()
    X_ruido = aplicar_ruido(X_orig, sigma=SPECKLE_SIGMA, seed=RANDOM_STATE)
    filtros_dict = aplicar_filtros(X_ruido)
    salvar_imagens_filtradas(filtros_dict, metadados, DIR_FILTROS_SALVOS)
    _, melhor_filtro, _ = calcular_metricas(X_orig, filtros_dict)

    paineis = [X_orig[0], X_ruido[0]] + [
        filtros_dict[nome][0] for nome in ["Média 3x3", "Non-Local Means", "Difusão anisotrópica"]
    ]
    cv2.imwrite(
        str(DIR_RESULTADOS / "exemplo_comparacao.png"),
        cv2.cvtColor(np.hstack(paineis), cv2.COLOR_RGB2BGR),
    )
    print(f"[Concluído] Melhor filtro: {melhor_filtro}")


def _executar_apenas_classificacao() -> None:
    # Roda descritores, classificadores, gráfico de acurácia e análise comparativa usando o melhor filtro
    _preparar_diretorios_saida()
    X_orig, y, _, _ = carregar_base()
    X_ruido = aplicar_ruido(X_orig, sigma=SPECKLE_SIGMA, seed=RANDOM_STATE)
    filtros_dict = aplicar_filtros(X_ruido)
    _, melhor_filtro, _ = calcular_metricas(X_orig, filtros_dict)
    X_filt_melhor = filtros_dict[melhor_filtro]

    resultados_acc, melhor_comb, pacotes, _ = treinar_classificadores(X_filt_melhor, y)
    plotar_acuracia(resultados_acc, DIR_RESULTADOS / "acuracia_combinacoes.png")

    chave_melhor = f"{melhor_comb[0]} + {melhor_comb[1]}"
    pacote_final = pacotes[chave_melhor]
    pacote_final["filtro_escolhido"] = melhor_filtro
    joblib.dump(pacote_final, str(CAMINHO_MODELO_PADRAO))
    print(f"[Modelo salvo] '{CAMINHO_MODELO_PADRAO}' ({chave_melhor}).")

    analisar_impacto_ruido_e_filtragem(X_orig, X_ruido, X_filt_melhor, y, melhor_comb)


def _executar_classificacao_imagem_nova() -> None:
    # Solicita o caminho de uma imagem externa (ou usa o caminho padrão) e exibe a previsão
    entrada = input(
        f"Informe o caminho da imagem [Enter para '{CAMINHO_NOVA_PADRAO}']: "
    ).strip().strip('"')
    caminho_alvo = Path(entrada) if entrada else CAMINHO_NOVA_PADRAO
    classe_prevista = classificar_imagem(caminho_alvo, CAMINHO_MODELO_PADRAO)
    print(f"[Resultado] '{caminho_alvo.name}' -> Classe prevista: {classe_prevista}")


def main() -> None:
    # Menu interativo com todas as operações disponíveis na pipeline do trabalho
    opcoes = {
        "a": ("Executar pipeline completa (todas as etapas e salvar resultados)", executar_pipeline_completa),
        "b": ("Padronizar base de imagens (data/Original -> data/uint8)", preparar_base_uint8),
        "c": ("Aplicar ruído speckle e comparar filtros (MSE, PSNR, SSIM)", _executar_apenas_filtragem),
        "d": ("Extrair descritores, treinar classificadores e gerar gráfico", _executar_apenas_classificacao),
        "e": ("Classificar uma imagem nova usando o modelo salvo", _executar_classificacao_imagem_nova),
        "s": ("Sair", None),
    }

    while True:
        print("\n=== MENU - PIPELINE PDI (EL NIÑO / LA NIÑA / NEUTRO) ===")
        for tecla, (descricao, _) in opcoes.items():
            print(f"[{tecla.upper()}] {descricao}")

        escolha = input("Escolha uma opção: ").strip().lower()
        if escolha == "s":
            print("Encerrando programa.")
            break

        if escolha not in opcoes:
            print("Opção inválida. Tente novamente.")
            continue

        _, acao = opcoes[escolha]
        try:
            acao()
        except Exception as erro:
            print(f"[Erro] {erro}")


if __name__ == "__main__":
    main()