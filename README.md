# AI vs. Human-Generated Images

Projeto de mineração de dados para explorar e classificar imagens como produzidas por humanos ou geradas por inteligência artificial. A análise, o pré-processamento e os experimentos estão no notebook [`notebooks/ai-vs-human.ipynb`](notebooks/ai-vs-human.ipynb).

## Requisitos

- Python 3.12 (versão usada no notebook).
- Acesso à internet para baixar a base de dados pelo KaggleHub.
- Espaço em disco para a base, que contém dezenas de milhares de imagens.
- GPU NVIDIA compatível com CUDA 13.2 recomendada para treinar os modelos. O `requirements.txt` fixa versões CUDA do PyTorch; em CPU ou com outra versão de CUDA, ajuste as dependências `torch` e `torchvision` antes de instalar.

## Instalação no Windows

No PowerShell, na pasta do projeto:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.txt
```

Se a ativação do ambiente virtual for bloqueada pela política do PowerShell, consulte a documentação do Windows sobre execução de scripts ou use o Python diretamente pelo caminho `.venv\Scripts\python.exe`.

## Como executar

Com o ambiente virtual ativado:

```powershell
jupyter lab
```

No navegador, abra `notebooks/ai-vs-human.ipynb`, selecione o kernel do ambiente `.venv` e execute as células em ordem, de cima para baixo. Também é possível iniciar com `jupyter notebook`.

Na primeira execução, o notebook baixa automaticamente a base `alessandrasala79/ai-vs-human-generated-dataset` pelo KaggleHub e a armazena no cache local do KaggleHub. Se o Kaggle solicitar autenticação ou acesso, configure suas credenciais e aceite os termos da base.

### Executar pelo VS Code

1. Instale as extensões **Python** (`ms-python.python`) e **Jupyter** (`ms-toolsai.jupyter`) da Microsoft.
2. Abra a pasta do projeto no VS Code.
3. Abra `notebooks/ai-vs-human.ipynb` e selecione o interpretador Python do ambiente virtual (`.venv\Scripts\python.exe` no Windows).
4. Selecione esse mesmo ambiente como kernel do notebook e execute as células em ordem.

As dependências do notebook devem estar instaladas no ambiente selecionado, conforme as instruções acima.

## Sobre os dados e o experimento

- A base rotulada é carregada de `train.csv`; o notebook a divide em treinamento, validação e teste interno.
- O conjunto oficial de teste não possui rótulos e é usado apenas para inferência na seção 5.2.
- Os rótulos usados são `0` para imagens humanas e `1` para imagens geradas por IA.
- As imagens são convertidas para RGB, redimensionadas para `384 × 384` e normalizadas antes de serem fornecidas à CNN.

## Saídas geradas

- `checkpoints/`: um arquivo `.pth` por modelo e seed, com os pesos, a configuração, as classes e a normalização das imagens. A pasta é ignorada pelo Git.
- `results/search_results.csv`: tabela consolidada dos trials da busca de hiperparâmetros, incluindo o tempo de cada trial (`duration_s`).
- `results/final_results.csv`: tabela consolidada das nove repetições do treinamento final, incluindo o tempo de cada repetição (`duration_s`).
- `results/test_predictions.csv`: probabilidades e rótulos previstos para o conjunto de teste oficial com o modelo selecionado (MobileNetV3-Small, melhor repetição), gerado na seção 5.2.

## Dependências

- [`requirements.txt`](requirements.txt): dependências principais do projeto.
- [`requirements-lock.txt`](requirements-lock.txt): versões fixadas do ambiente.
