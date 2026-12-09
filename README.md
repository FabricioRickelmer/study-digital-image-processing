# Classificação de Fases Climáticas ENSO (El Niño, La Niña e Neutro) com Processamento Digital de Imagens

Projeto prático da disciplina **Computação Gráfica e Processamento Digital de Imagens (ECOI24)** voltado à análise, restauração e classificação automática das fases do fenômeno **El Niño-Oscilação Sul (ENSO)** — **El Niño**, **La Niña** e **Neutro** — a partir de mapas globais de anomalia de Temperatura da Superfície do Mar (TSM/SST).

---

## Visão Geral do Problema

O fenômeno ENSO caracteriza-se por variações acopladas entre o oceano e a atmosfera no Pacífico Equatorial:

* **El Niño:** enfraquecimento dos ventos alísios e aquecimento anômalo das águas superficiais no Pacífico Central e Leste.
* **La Niña:** intensificação dos ventos alísios e resfriamento anômalo das águas superficiais na mesma região.
* **Neutro:** condição intermediária em que as anomalias térmicas permanecem próximas à média climatológica.

Neste trabalho, uma pipeline automatizada em Python padroniza os mapas climáticos, simula degradação por ruído multiplicativo, compara técnicas de filtragem espacial e não local, extrai descritores de forma/gradiente e textura e avalia classificadores supervisionados.

---

## Estrutura do Projeto

```text
Trabalho PDI/
├── data/
│   ├── Original/                  # Imagens originais separadas por classe (preservadas intactas)
│   │   ├── el-nino/
│   │   ├── la-nina/
│   │   └── neutro/
│   ├── uint8/                     # Cópias padronizadas em RGB uint8 (640x360)
│   │   ├── el-nino/
│   │   ├── la-nina/
│   │   └── neutro/
│   └── resultados/                # Saídas geradas automaticamente pela pipeline
│       ├── filtros/               # Imagens filtradas separadas por filtro e classe
│       │   ├── media_3x3/
│       │   ├── non_local_means/
│       │   └── difusao_anisotropica/
│       ├── acuracia_combinacoes.png
│       ├── exemplo_comparacao.png
│       └── resumo_resultados.txt
├── data_novas/                    # Pasta opcional para testar imagens externas fora da base
│   └── teste_novo.png
├── models/                        # Modelo treinado, scaler e parâmetros salvos
│   └── melhor_pipeline.joblib
├── src/
│   └── main.py                    # Script principal com menu interativo e pipeline completa
└── README.md
```

---

## Pipeline Metodológica

1. **Padronização da Base (`data/Original` $\rightarrow$ `data/uint8`):**
   * Conversão automática para formato `uint8` RGB de 3 canais.
   * Recorte proporcional `(0.0, 0.72, 0.0, 1.0)` para remoção da barra/legenda inferior e foco no mapa global.
   * Redimensionamento para resolução fixa de $640 \times 360$ pixels usando interpolação `INTER_AREA`.
2. **Simulação de Ruído:**
   * Aplicação de ruído multiplicativo **Speckle** definido por $I_{\text{ruído}} = I \cdot (1 + n)$, com $n \sim \mathcal{N}(0, \sigma^2)$ e $\sigma = 0{,}15$ (`RANDOM_STATE = 42`).
3. **Filtragem e Avaliação de Qualidade:**
   * Comparação entre três filtros: **Média $3 \times 3$**, **Non-Local Means** e **Difusão Anisotrópica** (implementada via suavização bilateral iterativa).
   * Avaliação quantitativa contra as imagens originais sem ruído via **MSE**, **PSNR** e **SSIM**, selecionando automaticamente o filtro com maior **SSIM** médio.
4. **Extração de Características e Classificação:**
   * Extração de descritores em escala de cinza: **HOG** (*Histogram of Oriented Gradients*) e **LBP** (*Local Binary Patterns* uniforme, $P=8, R=2$).
   * Divisão estratificada em **70% treino / 30% teste** (`stratify=y`), com `StandardScaler` ajustado exclusivamente sobre o conjunto de treino para evitar vazamento de dados.
   * Treinamento e avaliação dos classificadores **SVM** (kernel RBF) e **Naive Bayes** (`GaussianNB`), além de análise comparativa de impacto do ruído e da filtragem.

---

## Requisitos e Instalação

Certifique-se de ter o **Python 3.10+** instalado. Recomenda-se o uso de um ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente virtual:

* **Windows (PowerShell):**

  ```powershell
  .venv\Scripts\Activate.ps1
  ```
* **Linux / macOS:**

  ```bash
  source .venv/bin/activate
  ```

Instale as dependências necessárias:

```bash
pip install numpy opencv-python scikit-image scikit-learn matplotlib joblib
```

---

## Como Executar

1. Coloque as imagens originais da base nas pastas `data/Original/el-nino/`, `data/Original/la-nina/` e `data/Original/neutro/` (mínimo recomendado de 30 imagens por classe).
2. A partir da raiz do projeto (`Trabalho PDI`), execute:

```bash
python src/main.py
```

3. Utilize o **menu interativo** exibido no terminal:
   * **`[A]`** Executar pipeline completa (padronização, ruído, filtragem, treino, gráficos, modelo e log).
   * **`[B]`** Padronizar apenas a base de imagens (`data/Original` $\rightarrow$ `data/uint8`).
   * **`[C]`** Aplicar ruído *speckle* e comparar os três filtros (MSE, PSNR e SSIM).
   * **`[D]`** Extrair descritores, treinar classificadores e gerar o gráfico de acurácia.
   * **`[E]`** Classificar uma imagem nova externa utilizando o modelo salvo em `models/melhor_pipeline.joblib`.
   * **`[S]`** Encerrar o programa.

---

## Principais Saídas Geradas

* **`models/melhor_pipeline.joblib`:** arquivo serializado contendo o melhor classificador, `StandardScaler`, filtro vencedor, descritor e parâmetros de recorte/resolução.
* **`data/resultados/resumo_resultados.txt`:** relatório textual consolidado com métricas de filtragem, matrizes de confusão, relatórios de classificação e análise de impacto do ruído.
* **`data/resultados/acuracia_combinacoes.png`:** gráfico de barras comparando a acurácia no conjunto de teste entre `HOG + SVM`, `HOG + Naive Bayes`, `LBP + SVM` e `LBP + Naive Bayes`.
* **`data/resultados/exemplo_comparacao.png`:** painel visual lado a lado mostrando a imagem original, a versão com ruído *speckle* e os resultados dos três filtros.
* **`data/resultados/filtros/`:** todas as imagens filtradas organizadas por técnica de filtragem e classe climática.

---

## Fonte dos Dados e Créditos

* **Base de Imagens Climáticas:** Mapas de anomalia de Temperatura da Superfície do Mar obtidos da [NASA Scientific Visualization Studio (SVS)](https://svs.gsfc.nasa.gov/).
* **Ferramentas:** Python, NumPy, OpenCV, scikit-image, scikit-learn, Matplotlib e Joblib.
* **Apoio ao Desenvolvimento:** Ferramentas de inteligência artificial (Google Gemini) foram utilizadas como apoio na estruturação do código e na organização da documentação técnica.