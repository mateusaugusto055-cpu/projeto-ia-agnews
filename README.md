# projeto-ia-agnews
# Embeddings, Transformers e Fine-Tuning na classificação de notícias (AG News)

Projeto da Terceira Unidade — Inteligência Artificial (UFRN/DCA, Prof. Marcelo A. C. Fernandes) — Tema 1.

**Autor:** Mateus Augusto da Silva (matrícula 20230077523)

## O que o projeto faz

Compara, no AG News (4 classes), representações e estratégias de adaptação:

- **TF-IDF** (5.000 atributos, 1–2-gramas) e **all-MiniLM-L6-v2** (384 dimensões), cada um com Regressão Logística e Random Forest (200 árvores);
- **DistilBERT congelado** (controle) com Regressão Logística;
- **DistilBERT com fine-tuning completo** (3 épocas, lr 2e-5, lote 16, max_len 128).

Métricas: acurácia, precisão/recall/F1 macro, tempo de treino e latência. Também inclui matriz de confusão, projeções PCA/t-SNE, testes de McNemar, *bootstrap* do ΔF1 e explicações LIME (1 acerto e 1 erro).

Amostra: 8.000 exemplos de treino e 2.000 de teste, estratificada, semente 42.

## Como executar

1. Abra `Projeto_IA_AGNews_Colab.ipynb` no [Google Colab](https://colab.research.google.com/github/mateusaugusto055-cpu/projeto-ia-agnews/blob/main/Projeto_IA_AGNews_Colab.ipynb).
2. Ative a GPU: **Ambiente de execução → Alterar o tipo de ambiente de execução → T4 GPU**.
3. Execute tudo: **Ambiente de execução → Executar tudo**.
4. Os resultados (tabelas, figuras em 300 DPI, predições, LIME) são salvos em `outputs/`.

O conjunto de dados é baixado automaticamente do Hugging Face (`fancyzhx/ag_news`).

## Análise estatística

`analise_estatistica.py` reproduz intervalos de Wilson, testes de McNemar exatos e *bootstrap* pareado a partir de `predicoes_teste.csv`:

```
python analise_estatistica.py
```

## Ambiente utilizado

Colab gratuito, GPU NVIDIA Tesla T4; Python 3.13.16, PyTorch 2.14.1, Transformers 5.24.1, sentence-transformers 5.7.0, scikit-learn 1.6.1 (detalhes em `outputs/ambiente.json`).

## Observações

Os tempos variam com a carga do Colab. Resultados de uma única semente e partição.
