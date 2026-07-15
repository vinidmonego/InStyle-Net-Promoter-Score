# Previsão de Satisfação do Cliente — InStyle (Rede de Lojas de Roupas)

🏆 Desenvolvido durante hackathon da **Comunidade Data Science (CDS)**

## Contexto

A **InStyle**, uma das maiores redes de lojas de roupas dos EUA, enfrentava problemas crescentes de experiência do cliente à medida que escalava o faturamento: o time de produto tinha dificuldade em entender as necessidades dos clientes, o marketing não conseguia definir bem o cliente ideal, e picos de acesso no site/app causavam quedas de sistema, gerando reclamações.

Para conter o problema, foi montado um time interdisciplinar ("War Room") com profissionais de Produto, Marketing, Design, Dados e Desenvolvimento. Uma das primeiras ações emergenciais foi o atendimento pessoal a clientes insatisfeitos — mas isso exigia saber **antecipadamente quais clientes tendiam à insatisfação**, para agir antes da reclamação acontecer.

**Pergunta de negócio:** dado o perfil e a experiência de compra de um cliente, é possível prever se ele estará "Satisfeito" ou "Neutro/Insatisfeito"?

## Meu papel

Atuei em todas as etapas do projeto: descrição e limpeza dos dados, engenharia de features, construção do pipeline de pré-processamento, treinamento e comparação de múltiplos algoritmos, otimização de hiperparâmetros com Optuna e geração da submissão final.

## Dataset

- **Treino**: 103.904 registros de clientes, 24 colunas
- **Teste**: 25.976 registros, 23 colunas (sem a variável-alvo)
- Variáveis incluem: tipo de cliente, idade, tipo de compra, tamanho e distância da loja, avaliações de wifi, horário de funcionamento, facilidade de compra online, localização, limpeza, provador, sala de espera, atendimento, atraso de entrega/transportadora, entre outras.
- **Variável-alvo**: `Satisfaction` (`Satisfied` / `Neutral or Dissatisfaction`)

## Análise Exploratória

A base está razoavelmente balanceada entre as duas classes, o que favorece o uso de métricas como precisão sem grande necessidade de balanceamento adicional:

![Distribuição da satisfação](images/distribuicao_satisfacao.png)

Padrões observados durante a análise bivariada:

![Satisfação por tipo de cliente](images/satisfacao_tipo_cliente.png)

![Satisfação por tamanho da loja](images/satisfacao_tamanho_loja.png)

A análise exploratória automatizada (via [Sweetviz](https://github.com/fbdesignpro/sweetviz)) também apoiou a identificação de variáveis mais associadas à satisfação, como avaliações de wifi na loja, facilidade de compra online e atrasos de entrega.

## Preparação dos Dados e Pipeline

- Conversão da variável-alvo para binária (`0` = Neutral or Dissatisfaction, `1` = Satisfied)
- Split estratificado treino/validação (75/25), preservando a proporção das classes
- Pipeline com `ColumnTransformer`: One-Hot Encoding para variáveis categóricas (gênero, tipo de cliente, tipo de compra, tamanho da loja, entre outras) e tratamento de outliers/escala para variáveis numéricas via `RobustScaler`

## Modelagem

Foram comparados três algoritmos via validação cruzada, usando **precisão micro** como métrica principal:

| Modelo | Precisão (CV) |
|---|---|
| **LightGBM** | ~96,4% |
| **XGBoost** | ~96,3% |
| RandomForest | não executado (descartado por tempo de execução) |

O LightGBM foi escolhido para a etapa de otimização por apresentar o melhor equilíbrio entre desempenho e tempo de treinamento.

## Otimização de Hiperparâmetros

Utilizei o **Optuna** (amostrador TPE) para busca de hiperparâmetros do LightGBM, testando parâmetros como `num_leaves`, `max_depth`, `learning_rate`, `reg_alpha`, `reg_lambda`, `subsample` e `colsample_bytree` ao longo de várias rodadas de experimentação.

**Melhor resultado encontrado:** precisão de **~96,6%** na validação cruzada.

Após o tuning, o modelo final foi retreinado com o conjunto completo (treino + validação) e aplicado à base de teste para gerar a submissão.

## Resultados

- Precisão final na validação: **~96,5%**
- O processo passou por múltiplas iterações de feature selection (por exemplo, testar a inclusão/remoção da coluna `id` e de variáveis de atraso de transportadora), documentadas como comentários ao longo do notebook — reflexo do processo real de experimentação do hackathon.

## Próximos Passos

- Formalizar a seleção de features com testes estatísticos, em vez de comparação manual por tentativa e erro
- Executar o RandomForest como modelo adicional de comparação (não concluído por restrição de tempo do hackathon)
- Investigar interpretabilidade do modelo (SHAP) para apoiar o time de Customer Experience a entender **por que** um cliente tende à insatisfação, não só prever que ele está propenso a isso
- Integrar a previsão ao fluxo do time de atendimento, priorizando contato proativo com clientes de alta probabilidade de insatisfação

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook customer_satisfaction_prediction.ipynb
```

## Tecnologias

Python · pandas · scikit-learn · LightGBM · XGBoost · Optuna · Sweetviz · seaborn · matplotlib

---

*Projeto desenvolvido durante hackathon da Comunidade Data Science (CDS). O notebook reflete o processo real de experimentação (incluindo iterações e comparações registradas como comentários), preservado como evidência do processo de trabalho.*
