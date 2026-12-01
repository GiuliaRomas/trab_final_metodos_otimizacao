# Otimização de arquiteturas para classificação de nascentes

O projeto de classifica imagens de nascentes em quatro classes: Preservada, Moderada, Baixa e Não Preservada. A arquitetura combina os backbones ConvNeXt-Tiny e Swin-T, com configurações de ramos, atenção, fusão e classificador ajustáveis.

## Métodos de busca

O projeto implementa três métodos multiobjetivo para selecionar arquiteturas considerando o F1 macro de validação e o custo computacional em FLOPs:

- NSGA-II (`utils/ag.py`)
- Busca aleatória (`utils/random_search.py`)
- Hill Climbing (`utils/local_search.py`)

A lógica compartilhada de avaliação, contagem de FLOPs e parâmetros, análise de Pareto e gravação dos resultados está em `utils/architecture_search.py`.

## Estrutura do projeto

- `configs/config.py`: caminhos, parâmetros de treinamento, seeds, folds e espaço de busca.
- `models/convnext_swin.py`: arquitetura ConvNeXt-Tiny/Swin-T.
- `utils/`: treinamento, avaliação, validação espacial e métodos de otimização.
- `notebooks/optimization/`: notebooks das buscas e comparação dos resultados.
- `notebooks/optimized_models/`: modelo de referência, modelos finais e comparação.
- `data/`: dados de imagens e grupos espaciais usados pela validação.
- `results/`, `logs/` e `checkpoints/`: resultados, registros de execução e pesos dos modelos.

## Dados esperados

Os caminhos são definidos em `configs/config.py`. Por padrão, o projeto espera:

- Imagens de treino em `data/dataset/treino/`.
- Imagens de teste em `data/dataset/teste/`.
- Grupos espaciais em `data/amostras/amostra_final.shp`.

O shapefile e os arquivos auxiliares associados precisam estar disponíveis. A otimização usa os folds definidos em `OPTIMIZATION_FOLDS`. No momento, a configuração seleciona somente o fold 1. Os notebooks dos modelos finais podem executar validação cruzada com cinco folds.

## Instalação

Em um ambiente virtual, instale as dependências com:


```bash
python -m pip install -r requirements.txt
```

## Execução

Abra os notebooks a partir da pasta raiz do projeto para que os imports e caminhos sejam encontrados. Os notebooks de otimização são:

1. `notebooks/optimization/01_optimization_ag.ipynb` — NSGA-II.
2. `notebooks/optimization/02_optimization_random_search.ipynb` — busca aleatória.
3. `notebooks/optimization/03_optimization_local_search.ipynb` — Hill Climbing.
4. `notebooks/optimization/04_optimization_comparison.ipynb` — comparação das buscas.

Os notebooks de modelos finais e comparação ficam em `notebooks/optimized_models/`: `06_model_architecture_reference.ipynb`, os notebooks `07` a `10` dos modelos finais e `11_optimized_models_comparison.ipynb`.

Os resultados das buscas são gravados em `results/architecture_optimization_fold1_p40_g20_pc100_branch_modes/`. Os registros de execução ficam em `logs/`.