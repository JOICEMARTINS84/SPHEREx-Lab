# SPHEREx-Lab

**Joice Souza Martins Santos** — Matemática, astrônoma amadora e pesquisadora independente (Brasil).

**Como distinguir, nas imagens do SPHEREx, a luz de uma fonte astronômica de um sinal produzido pelo ruído ou pelo detector?** O projeto investiga essa pergunta com dados públicos do telescópio. Estudamos como o brilho se distribui pelos pixels e com que precisão conseguimos localizar a fonte no céu.

## Organização

- Scripts Python dos experimentos 001 e 003–017, incluindo a variante 012 D6.
- A numeração 002 foi pulada intencionalmente; não corresponde a um experimento realizado.
- `experimento_012_D6.csv` e `resultados_016/dados_individuais.csv`: entradas do Experimento 017.
- `resultados_017/`: métricas, ajustes individuais, auditoria, offsets, bootstrap e metadados.

## Experimento 017

**Quando o modelo reproduz melhor o brilho dos pixels, a posição estimada da fonte também fica mais próxima da posição de referência do catálogo Gaia?**

Em uma exposição do detector 6, usamos 130 fontes para calibração e outras 130 para avaliação. Para cada fonte de avaliação, comparamos o ajuste original com o ajuste de múltiplas células. Medimos a qualidade do ajuste ao brilho pelo R² e o erro de posição pela distância angular corrigida até a referência Gaia.

Com o ajuste de múltiplas células, o erro de posição aumentou em 101 fontes e diminuiu em 29. Em 45 das 130 fontes, o R² aumentou mais de 0,000001, corte usado para desconsiderar diferenças numéricas muito pequenas. **Em 42 dessas 45 fontes, o modelo reproduziu melhor o brilho, mas a posição estimada ficou mais distante da referência Gaia.**

Esse resultado descreve a localização das fontes nessa exposição. A amostra foi selecionada com auxílio do Gaia, o que limita a independência do controle. Distinguir fontes de artefatos do detector continua sendo uma questão aberta.

- [Métricas](resultados_017/metricas.csv)
- [Ajustes individuais](resultados_017/ajustes_individuais.csv)
- [Protocolo e limitações](resultados_017/metadados.json)
- [Código](experimento_017.py)

## Reprodução

Instale numpy, pandas, scipy, matplotlib e astropy em um ambiente Python compatível.

```bash
python experimento_017.py --self-test
python experimento_017.py --csv experimento_012_D6.csv --fase resultados_016/dados_individuais.csv --out reproducoes/017
```

A execução integral exige o FITS original, que pode ser obtido no IRSA (ou fornecido com `--fits`). O script verifica hashes SHA-256 das entradas. Não foram reexecutados todos os pipelines durante a organização do repositório. Os demais arquivos históricos e figuras estão sendo organizados; nem todas as etapas possuem todos os insumos recuperados.

## Fontes e diário

- [Matemática & Contexto](https://matematicacontexto.wpcomstaging.com/)
- [Dados FITS no IRSA](https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2/2026W13_2A/l2b-v27-2026-237/6/level2_2026W13_2A_0238_1D6_spx_l2b-v27-2026-237.fits)

Resultados exploratórios, sem revisão por pares. Não demonstram descoberta de novos objetos nem redução da taxa de falsos positivos.
