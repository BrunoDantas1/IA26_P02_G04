"""
03_clusters.py
Etapa 3 — Aprendizagem Não Supervisionada: Clustering (K-Means)

Este ficheiro contém a versão Python do trabalho desenvolvido em 03_clusters.ipynb.
Coloque-o na raiz do repositório, ao lado da pasta "data".

Dataset esperado:
    data/Cleaned_Housing_Association_Properties.csv

Não utiliza bibliotecas de Machine Learning. O K-Means e o Silhouette Score
são implementados com Python, NumPy e Pandas.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# 1. Configuração
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Cleaned_Housing_Association_Properties.csv"

# Variáveis utilizadas para agrupar os postcodes.
FEATURES = ["TotalProperties", "FractionHAProperties"]

# Valores de K a testar.
K_VALUES = range(2, 9)

# Número de inicializações independentes para cada K.
N_INIT = 10
RANDOM_STATE = 42

# Depois de observar os gráficos de Elbow e Silhouette, alterar este valor
# para o K que fizer mais sentido. O valor 3 é apenas um ponto de partida.
K_ESCOLHIDO = 3


# ---------------------------------------------------------------------
# 2. Carregamento e exploração inicial dos dados
# ---------------------------------------------------------------------

def carregar_dados(path: Path) -> pd.DataFrame:
    """Lê o CSV e verifica se as colunas necessárias existem."""
    if not path.exists():
        raise FileNotFoundError(
            f"Não foi encontrado o dataset: {path}\n"
            "Confirma que o CSV está dentro da pasta 'data'."
        )

    df = pd.read_csv(path)

    colunas_em_falta = [col for col in FEATURES if col not in df.columns]
    if colunas_em_falta:
        raise ValueError(
            "O dataset não contém as colunas necessárias: "
            + ", ".join(colunas_em_falta)
        )

    return df


def explorar_dados(df: pd.DataFrame) -> None:
    """Apresenta informação geral sobre o dataset."""
    print("\n--- Primeiras linhas ---")
    print(df.head())

    print("\n--- Dimensão do dataset ---")
    print(f"{df.shape[0]} linhas e {df.shape[1]} colunas")

    print("\n--- Tipos de dados ---")
    print(df.dtypes)

    print("\n--- Valores em falta ---")
    print(df.isna().sum())

    print("\n--- Registos duplicados ---")
    print(df.duplicated().sum())

    print("\n--- Estatísticas das variáveis selecionadas ---")
    print(df[FEATURES].describe())


# ---------------------------------------------------------------------
# 3. Preparação dos dados e análise de outliers
# ---------------------------------------------------------------------

def preparar_dados(df: pd.DataFrame):
    """
    Seleciona as variáveis, converte-as para valores numéricos e remove
    apenas registos sem valores válidos nas variáveis usadas no clustering.
    Os outliers são analisados, mas não são removidos automaticamente.
    """
    dados = df.copy()

    for coluna in FEATURES:
        dados[coluna] = pd.to_numeric(dados[coluna], errors="coerce")

    validos = dados[FEATURES].notna().all(axis=1)
    dados = dados.loc[validos].copy()

    # O K-Means necessita de valores finitos.
    finitos = np.isfinite(dados[FEATURES].to_numpy(dtype=float)).all(axis=1)
    dados = dados.loc[finitos].copy()

    if len(dados) < 2:
        raise ValueError("Não existem registos válidos suficientes para clustering.")

    return dados


def analisar_outliers(dados: pd.DataFrame) -> None:
    """Mostra boxplots e contabiliza outliers através da regra IQR."""
    print("\n--- Análise de outliers (regra IQR) ---")

    for coluna in FEATURES:
        q1 = dados[coluna].quantile(0.25)
        q3 = dados[coluna].quantile(0.75)
        iqr = q3 - q1
        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr

        quantidade = (
            (dados[coluna] < limite_inferior)
            | (dados[coluna] > limite_superior)
        ).sum()

        print(f"{coluna}: {quantidade} possíveis outliers")

    dados[FEATURES].plot(
        kind="box",
        subplots=True,
        layout=(1, len(FEATURES)),
        figsize=(10, 4),
        sharey=False,
        title="Análise de outliers"
    )
    plt.tight_layout()
    plt.show()


def normalizar_zscore(valores: np.ndarray):
    """Aplica normalização Z-score e devolve dados, médias e desvios-padrão."""
    medias = valores.mean(axis=0)
    desvios = valores.std(axis=0)

    # Evita divisão por zero quando uma variável é constante.
    desvios[desvios == 0] = 1.0

    normalizados = (valores - medias) / desvios
    return normalizados, medias, desvios


# ---------------------------------------------------------------------
# 4. Implementação do K-Means de raiz
# ---------------------------------------------------------------------

def distancia_euclidiana(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula a distância euclidiana entre dois pontos."""
    return float(np.sqrt(np.sum((a - b) ** 2)))


def atribuir_clusters(X: np.ndarray, centroides: np.ndarray) -> np.ndarray:
    """Atribui cada observação ao centroide mais próximo."""
    distancias = np.sqrt(
        ((X[:, np.newaxis, :] - centroides[np.newaxis, :, :]) ** 2).sum(axis=2)
    )
    return np.argmin(distancias, axis=1)


def calcular_wcss(X: np.ndarray, etiquetas: np.ndarray,
                  centroides: np.ndarray) -> float:
    """Calcula a soma dos quadrados das distâncias dentro dos clusters."""
    total = 0.0

    for cluster_id in range(len(centroides)):
        pontos = X[etiquetas == cluster_id]
        if len(pontos) > 0:
            total += ((pontos - centroides[cluster_id]) ** 2).sum()

    return float(total)


def kmeans_uma_execucao(
    X: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iter: int = 300,
    tolerancia: float = 1e-4
):
    """Executa uma inicialização do K-Means."""
    n_amostras = X.shape[0]

    if k < 1 or k > n_amostras:
        raise ValueError("K tem de estar entre 1 e o número de observações.")

    indices = rng.choice(n_amostras, size=k, replace=False)
    centroides = X[indices].copy()

    for _ in range(max_iter):
        etiquetas = atribuir_clusters(X, centroides)
        novos_centroides = centroides.copy()

        for cluster_id in range(k):
            pontos = X[etiquetas == cluster_id]

            if len(pontos) > 0:
                novos_centroides[cluster_id] = pontos.mean(axis=0)
            else:
                # Se um cluster ficar vazio, reposiciona o centroide
                # no ponto atualmente mais afastado do centroide atribuído.
                distancias_ao_centro = np.sqrt(
                    ((X - centroides[etiquetas]) ** 2).sum(axis=1)
                )
                indice = int(np.argmax(distancias_ao_centro))
                novos_centroides[cluster_id] = X[indice]

        deslocamento = np.sqrt(
            ((novos_centroides - centroides) ** 2).sum()
        )
        centroides = novos_centroides

        if deslocamento < tolerancia:
            break

    etiquetas = atribuir_clusters(X, centroides)
    wcss = calcular_wcss(X, etiquetas, centroides)

    return etiquetas, centroides, wcss


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = N_INIT,
    random_state: int = RANDOM_STATE
):
    """
    Executa o K-Means várias vezes e conserva a solução com menor WCSS.
    """
    melhor_resultado = None
    melhor_wcss = float("inf")

    rng = np.random.default_rng(random_state)

    for _ in range(n_init):
        etiquetas, centroides, wcss = kmeans_uma_execucao(X, k, rng)

        if wcss < melhor_wcss:
            melhor_wcss = wcss
            melhor_resultado = (etiquetas, centroides, wcss)

    return melhor_resultado


# ---------------------------------------------------------------------
# 5. Silhouette Score implementado sem bibliotecas de Machine Learning
# ---------------------------------------------------------------------

def silhouette_score_manual(
    X: np.ndarray,
    etiquetas: np.ndarray,
    max_amostras: int = 2000,
    random_state: int = RANDOM_STATE
) -> float:
    """
    Calcula uma versão manual do Silhouette Score.

    Para limitar o consumo de memória, usa uma amostra aleatória quando
    existem mais de max_amostras observações.
    """
    clusters = np.unique(etiquetas)

    if len(clusters) < 2:
        return float("nan")

    rng = np.random.default_rng(random_state)

    if len(X) > max_amostras:
        indices = rng.choice(len(X), size=max_amostras, replace=False)
        X_calc = X[indices]
        etiquetas_calc = etiquetas[indices]
    else:
        X_calc = X
        etiquetas_calc = etiquetas

    clusters_calc = np.unique(etiquetas_calc)
    if len(clusters_calc) < 2:
        return float("nan")

    # Matriz de distâncias entre os pontos da amostra.
    distancias = np.sqrt(
        ((X_calc[:, np.newaxis, :] - X_calc[np.newaxis, :, :]) ** 2).sum(axis=2)
    )

    valores_silhouette = []

    for i in range(len(X_calc)):
        cluster_atual = etiquetas_calc[i]
        mascara_propria = etiquetas_calc == cluster_atual
        mascara_propria[i] = False

        if mascara_propria.sum() == 0:
            valores_silhouette.append(0.0)
            continue

        a = distancias[i, mascara_propria].mean()

        distancias_outros_clusters = []
        for outro_cluster in clusters_calc:
            if outro_cluster == cluster_atual:
                continue

            mascara_outro = etiquetas_calc == outro_cluster
            if mascara_outro.any():
                distancias_outros_clusters.append(
                    distancias[i, mascara_outro].mean()
                )

        if not distancias_outros_clusters:
            valores_silhouette.append(0.0)
            continue

        b = min(distancias_outros_clusters)
        denominador = max(a, b)

        valor = 0.0 if denominador == 0 else (b - a) / denominador
        valores_silhouette.append(valor)

    return float(np.mean(valores_silhouette))


# ---------------------------------------------------------------------
# 6. Escolha do melhor K: Elbow e Silhouette
# ---------------------------------------------------------------------

def testar_valores_k(X: np.ndarray) -> pd.DataFrame:
    """Testa K=2..8 e devolve WCSS e Silhouette Score."""
    resultados = []

    for k in K_VALUES:
        if k >= len(X):
            print(f"K={k} ignorado: existem poucas observações.")
            continue

        etiquetas, centroides, wcss = kmeans(X, k)
        silhouette = silhouette_score_manual(X, etiquetas)

        resultados.append({
            "K": k,
            "WCSS": wcss,
            "Silhouette": silhouette
        })

        print(
            f"K={k}: WCSS={wcss:.4f} | "
            f"Silhouette={silhouette:.4f}"
        )

    resultados_df = pd.DataFrame(resultados)

    if resultados_df.empty:
        raise ValueError("Não foi possível testar os valores de K definidos.")

    return resultados_df


def apresentar_metricas(resultados: pd.DataFrame) -> None:
    """Apresenta tabela e gráficos das métricas."""
    print("\n--- Resultados da escolha de K ---")
    print(resultados.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(resultados["K"], resultados["WCSS"], marker="o")
    ax.set_title("Método do Cotovelo (Elbow)")
    ax.set_xlabel("Número de clusters (K)")
    ax.set_ylabel("WCSS")
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(resultados["K"], resultados["Silhouette"], marker="o")
    ax.set_title("Silhouette Score por K")
    ax.set_xlabel("Número de clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.grid(True)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# 7. Caracterização dos clusters
# ---------------------------------------------------------------------

def caracterizar_clusters(
    dados: pd.DataFrame,
    X_normalizado: np.ndarray,
    k: int
):
    """Executa o K-Means escolhido e caracteriza os grupos na escala original."""
    etiquetas, centroides_norm, wcss = kmeans(X_normalizado, k)

    resultado = dados.copy()
    resultado["Cluster"] = etiquetas

    print(f"\n--- Resultado final para K={k} ---")
    print(f"WCSS: {wcss:.4f}")

    print("\n--- Número de registos por cluster ---")
    print(resultado["Cluster"].value_counts().sort_index())

    print("\n--- Médias por cluster (escala original) ---")
    print(resultado.groupby("Cluster")[FEATURES].mean())

    print("\n--- Medianas por cluster (escala original) ---")
    print(resultado.groupby("Cluster")[FEATURES].median())

    # Gráfico na escala original.
    fig, ax = plt.subplots(figsize=(8, 6))

    for cluster_id in sorted(resultado["Cluster"].unique()):
        grupo = resultado[resultado["Cluster"] == cluster_id]
        ax.scatter(
            grupo[FEATURES[0]],
            grupo[FEATURES[1]],
            label=f"Cluster {cluster_id}",
            alpha=0.65
        )

    # Converte os centroides normalizados para a escala original.
    medias = dados[FEATURES].to_numpy(dtype=float).mean(axis=0)
    desvios = dados[FEATURES].to_numpy(dtype=float).std(axis=0)
    desvios[desvios == 0] = 1.0
    centroides_originais = centroides_norm * desvios + medias

    ax.scatter(
        centroides_originais[:, 0],
        centroides_originais[:, 1],
        marker="X",
        s=180,
        label="Centroides"
    )

    ax.set_title(f"Clusters de postcodes (K={k})")
    ax.set_xlabel(FEATURES[0])
    ax.set_ylabel(FEATURES[1])
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()

    # Distribuição por área administrativa, se a coluna existir.
    colunas_area = ["WARD", "CONSTITUENCY"]
    for coluna in colunas_area:
        if coluna in resultado.columns:
            print(f"\n--- Distribuição dos clusters por {coluna} ---")
            print(pd.crosstab(resultado[coluna], resultado["Cluster"]))

    # Exportação dos resultados.
    caminho_resultados = BASE_DIR / "clusters_resultados.csv"
    caminho_resumo = BASE_DIR / "resumo_clusters.csv"

    resultado.to_csv(caminho_resultados, index=False)
    resumo = resultado.groupby("Cluster")[FEATURES].agg(
        ["count", "mean", "median"]
    )
    resumo.to_csv(caminho_resumo)

    print("\nFicheiros exportados:")
    print(f"- {caminho_resultados}")
    print(f"- {caminho_resumo}")

    return resultado


# ---------------------------------------------------------------------
# 8. Execução principal
# ---------------------------------------------------------------------

def main() -> None:
    print("=== Etapa 3: Clustering com K-Means ===")

    df = carregar_dados(DATA_PATH)
    explorar_dados(df)

    dados = preparar_dados(df)
    print(f"\nRegistos válidos utilizados: {len(dados)}")

    analisar_outliers(dados)

    X_original = dados[FEATURES].to_numpy(dtype=float)
    X_normalizado, medias, desvios = normalizar_zscore(X_original)

    print("\n--- Normalização Z-score ---")
    print("Médias:", medias)
    print("Desvios-padrão:", desvios)

    resultados_k = testar_valores_k(X_normalizado)
    apresentar_metricas(resultados_k)

    if K_ESCOLHIDO not in resultados_k["K"].tolist():
        raise ValueError(
            f"K_ESCOLHIDO={K_ESCOLHIDO} não foi testado. "
            "Altera K_ESCOLHIDO para um valor disponível."
        )

    print(
        "\nNota: confirma os gráficos de Elbow e Silhouette antes de "
        "fixares o K escolhido."
    )
    caracterizar_clusters(dados, X_normalizado, K_ESCOLHIDO)


if __name__ == "__main__":
    main()
