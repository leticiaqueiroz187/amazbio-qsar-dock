# amazbio-qsar-dock

Pipeline inicial em Python e RDKit para curadoria molecular, calculo de descritores e divisao por scaffold.

## Progresso atual
- `src/curation.py`: validacao, padronizacao de SMILES, InChIKey e propriedades basicas.
- `src/features.py`: Morgan Fingerprints, descritores e divisao treino/teste por Bemis-Murcko scaffold.
