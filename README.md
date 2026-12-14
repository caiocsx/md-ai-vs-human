# AI vs. Human-Generated Images

Projeto de mineração de dados para classificar imagens como **produzidas por humanos** ou **geradas por inteligência artificial**.

O repositório contém dois componentes principais:

- **Notebook** (`notebooks/ai-vs-human.ipynb`): análise exploratória, preparação dos dados, treinamento, comparação de modelos e inferência no conjunto de teste oficial.
- **API** (`app/`): serviço simples com FastAPI que carrega o melhor modelo treinado e faz inferência em imagens enviadas pelo usuário.

## Visão geral

- **Tarefa:** classificação binária de imagens (`Humana` x `IA`).
- **Base de dados:** [AI vs. Human-Generated Images](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset), baixada automaticamente pelo KaggleHub no notebook.
- **Modelo selecionado para a aplicação:** MobileNetV3-Small (transfer learning), repetição com melhor F1 de validação (`seed 42`).
- **Pré-processamento usado no treino e na API:** conversão para RGB, *letterbox* para `384x384` (preserva proporção) e normalização com médias/desvios do ImageNet.

## Estrutura do projeto

```text
.
├── app/
│   ├── main.py                 # API FastAPI (endpoints de inferência)
│   └── model.py                # Carregamento do checkpoint e pré-processamento
├── notebooks/
│   └── ai-vs-human.ipynb       # Notebook principal (EDA, treino, avaliação e inferência)
├── checkpoints/                # Checkpoints .pth gerados pelo notebook (ignorado no Git)
├── results/                    # CSVs com resultados e previsões
├── requirements.txt            # Dependências principais
├── requirements-lock.txt       # Versões fixadas do ambiente
└── README.md
```

## Requisitos

- Python 3.12 (versão usada no projeto).
- Acesso à internet na primeira execução do notebook (download da base pelo KaggleHub).
- Espaço em disco para a base de dados (dezenas de milhares de imagens).
- Para usar a API, é necessário ter o checkpoint do modelo em `checkpoints/mobilenet_v3_small_seed_42.pth`.

Observação sobre GPU/PyTorch:

- O `requirements.txt` está configurado para PyTorch com CUDA 13.2 (`+cu132`), recomendado para treino.
- Em CPU, ou com outra versão de CUDA, ajuste as dependências `torch` e `torchvision` antes de instalar.
- A API funciona em CPU ou GPU (usa GPU automaticamente se o PyTorch detectar CUDA).

## Instalação (Windows / PowerShell)

Na pasta do projeto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.txt
```

Se a ativação do ambiente virtual for bloqueada pela política do PowerShell, você pode executar sem ativar usando o Python do ambiente:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.txt
```

## Como executar a API

A API carrega o checkpoint `checkpoints/mobilenet_v3_small_seed_42.pth` na inicialização.

### 1. Iniciar o servidor

Na raiz do projeto:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Se o ambiente virtual estiver ativado, também funciona:

```powershell
uvicorn app.main:app --reload
```

Servidor padrão:

- API: `http://127.0.0.1:8000`
- Documentação interativa (Swagger): `http://127.0.0.1:8000/docs`

### 2. Endpoints disponíveis

| Método | Endpoint | Descrição |
|---|---|---|
| `POST` | `/predict` | Classifica **uma** imagem |
| `POST` | `/predict/batch` | Classifica **várias** imagens |

Campos do formulário (`multipart/form-data`):

- `/predict`: campo `file`
- `/predict/batch`: campo `files` (repetido para cada imagem)

#### Exemplo de resposta (`/predict`)

```json
{
  "filename": "imagem.jpg",
  "predicted_label": "Humana",
  "predicted_index": 0,
  "probability_ai": 0.0057,
  "probability_human": 0.9943
}
```

Interpretação:

- `predicted_label`: classe prevista (`Humana` ou `IA`).
- `predicted_index`: `0 = Humana`, `1 = IA` (mesma convenção do notebook).
- `probability_ai`: probabilidade estimada para a classe IA (limiar de 0,5).
- `probability_human`: probabilidade estimada para a classe Humana.

## Como executar o notebook

O notebook contém o pipeline completo (exploração, preparação, busca de hiperparâmetros, treino final, comparação e inferência).

### Jupyter

```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```

Depois, abra `notebooks/ai-vs-human.ipynb` e execute as células em ordem (de cima para baixo), usando o kernel do `.venv`.

### VS Code

1. Instale as extensões **Python** (`ms-python.python`) e **Jupyter** (`ms-toolsai.jupyter`).
2. Abra a pasta do projeto no VS Code.
3. Abra `notebooks/ai-vs-human.ipynb`.
4. Selecione o interpretador/kernel do ambiente `.venv` e execute as células em ordem.

### Observações sobre a execução do notebook

- Na primeira execução, a base é baixada automaticamente pelo KaggleHub e armazenada no cache local.
- O treinamento completo (busca + treino final) é demorado (pode levar muitas horas, dependendo do hardware).

## Modelo selecionado (resumo)

Foram comparados três modelos no teste interno (média de 3 seeds):

- **CNN personalizada** (baseline)
- **ResNet18** (transfer learning)
- **MobileNetV3-Small** (transfer learning)

O **MobileNetV3-Small** foi selecionado para a aplicação por apresentar:

- melhor F1 médio no teste interno;
- melhor repetição individual do experimento (`seed 42`);
- menor custo de treinamento entre os modelos comparados.

A API usa esse checkpoint selecionado para inferência.

## Saídas geradas

- `checkpoints/`: um arquivo `.pth` por modelo/seed (pesos e metadados do experimento). Pasta ignorada pelo Git.
- `results/search_results.csv`: resultados da busca de hiperparâmetros (inclui `duration_s`).
- `results/final_results.csv`: resultados consolidados do treinamento final (inclui `duration_s`).
- `results/test_predictions.csv`: previsões no conjunto de teste oficial (gerado pelo notebook na seção de inferência).

## Dependências

- [`requirements.txt`](requirements.txt): dependências principais.
- [`requirements-lock.txt`](requirements-lock.txt): versões fixadas do ambiente.
