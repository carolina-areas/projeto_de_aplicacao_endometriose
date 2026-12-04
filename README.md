# Segmentação de lesões de endometriose em ultrassom: U-Net e nnU-Net

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/carolina-areas/projeto_de_aplicacao_endometriose/blob/main/segmentacao_endometriose.ipynb)

Projeto de aplicação da disciplina Aprendizado de Máquina para Saúde (IC-UFF, 2026.2), de Ana Beatriz Ferreira e Carolina Arêas.

Todo o trabalho está no notebook [`segmentacao_endometriose.ipynb`](segmentacao_endometriose.ipynb): download dos dados, pré-processamento, modelos, resultados e gráficos.

| Método (teste: 44 pacientes, 175 imagens) | DSC | Jaccard |
|---|---|---|
| Regra de limiar de brilho | 0,346 ± 0,156 | 0,220 ± 0,123 |
| U-Net | **0,836 ± 0,185** | **0,751 ± 0,212** |
| nnU-Net | **0,882 ± 0,136** | **0,810 ± 0,174** |

## 1. Motivação e objetivo

A endometriose é uma doença crônica em que um tecido semelhante ao endométrio cresce fora do útero, e atinge cerca de 10% das mulheres em idade reprodutiva. O ultrassom é um exame acessível para investigá-la, mas a leitura depende muito da experiência de quem o realiza.

O objetivo é delimitar, pixel a pixel, a lesão de endometriose em imagens de ultrassom, e comparar uma U-Net configurada por nós com o nnU-Net. Uma regra simples de brilho serve de referência. A principal base metodológica é o trabalho de Tank et al., que compara U-Net e nnU-Net na segmentação do útero.

## 2. Dataset

### 2.1 Descrição

*Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions* (GZUCMEMsdata), de Liu et al. (2026).

**Link:** https://doi.org/10.6084/m9.figshare.31927908

- 781 imagens (763 transvaginais e 18 transretais) de 218 exames, um por paciente.
- Coletadas entre 2013 e 2018 em quatro unidades de um hospital chinês, com quatro aparelhos.
- Todas têm lesão, de casos confirmados por cirurgia, com máscara e polígono desenhados manualmente.
- Os laudos citam cisto de chocolate (endometrioma) em 210 dos 218 exames, então a base é dominada por esse tipo de lesão.

O uso é restrito a fins acadêmicos não comerciais, segundo a documentação da base.

### 2.2 Pré-processamento

As imagens trazem marcas do aparelho, entre elas cruzes de medida em cima da lesão, que poderiam servir de atalho para o modelo.

1. **Gabarito 0/1:** a máscara vermelha vira 1 e o resto 0, com contornos preenchidos. Se ela não concorda com o polígono (DSC < 0,9), usa-se o polígono (774 casos pela máscara, 7 pelo polígono).
2. **Exclusão:** 25 imagens com mapa colorido (elastografia ou Doppler) saem, porque a cor cobre o tecido. Restam **756 imagens de 217 pacientes**.
3. **Marcas coloridas:** identificadas no espaço HSV e apagadas por *inpainting* (Telea). A imagem passa para tons de cinza.
4. **Textos e recorte:** textos soltos fora do leque são apagados e a imagem é recortada em volta dele. O mesmo recorte vale para o gabarito.

A limpeza não é completa: em parte das imagens restam o nome do aparelho e a caixa com as medidas, e em 2 imagens o recorte exclui parte da lesão.

![Antes e depois da limpeza](figuras/limpeza_antes_depois.png)

*Imagem original (esquerda) e limpa, com o gabarito em vermelho (direita).*

## 3. Modelos

### 3.1 Formalização

Dada uma imagem $x \in [0,1]^{H \times W}$, o modelo $f_\theta$ estima a probabilidade de cada pixel ser lesão, $\hat{y}_{ij} = \sigma\big(f_\theta(x)_{ij}\big)$, com $\sigma(z) = 1/(1 + e^{-z})$. A máscara prevista é $\hat{m}_{ij} = 1$ se $\hat{y}_{ij} \ge 0{,}5$, e $0$ caso contrário. O gabarito é $y_{ij} \in \{0,1\}$.

O treino busca os parâmetros que minimizam a perda média no conjunto de treino $\mathcal{T}$:

$$\theta^* = \arg\min_\theta \frac{1}{|\mathcal{T}|}\sum_{(x,y) \in \mathcal{T}} \mathcal{L}(y, \hat{y})$$

A perda da U-Net soma a entropia cruzada binária e a perda Dice suave, com $N$ pixels e $\varepsilon = 1$:

$$\mathcal{L} = -\frac{1}{N}\sum_{ij}\Big[y_{ij}\log \hat{y}_{ij} + (1 - y_{ij})\log(1 - \hat{y}_{ij})\Big] + 1 - \frac{2\sum_{ij} y_{ij}\hat{y}_{ij} + \varepsilon}{\sum_{ij} y_{ij} + \sum_{ij} \hat{y}_{ij} + \varepsilon}$$

### 3.2 U-Net

Escrita em PyTorch, com 7,76 milhões de parâmetros e pesos iniciais aleatórios: 5 níveis (32 a 512 canais), conexões de atalho entre codificador e decodificador e entrada de 256 × 256.

- Adam (taxa inicial 0,001, decaimento de pesos 0,0001), lotes de 8.
- Taxa dividida por 2 após 8 épocas sem melhora do DSC de validação.
- Máximo de 150 épocas, com parada antecipada após 25 sem melhora.
- Aumento de dados no treino: espelhamento horizontal, rotação (±15°), zoom (0,9 a 1,1) e variação de brilho e contraste.

### 3.3 nnU-Net

O nnU-Net (v2, configuração 2D) é um método que configura sozinho a rede e o treino a partir dos dados. Aqui escolheu recortes de 448 × 768, lotes de 9 e uma U-Net de 8 níveis. Por limite de GPU, treinamos **5 épocas por fold**, e não as 1000 do padrão.

### 3.4 Referência sem aprendizado

Dentro do leque, é lesão todo pixel mais escuro que um limiar. O limiar (135), a suavização gaussiana (9 × 9) e a opção de manter só a maior mancha (não) foram escolhidos pelo DSC médio no treino.

### 3.5 Método de validação

Toda divisão é feita **por paciente**, para que imagens da mesma pessoa não fiquem em partes diferentes.

- **Teste:** separado antes de qualquer treino. Não participou do ajuste nem da escolha de época de nenhum modelo.
- **U-Net:** uma divisão fixa de treino e validação; a validação escolhe a época.
- **nnU-Net:** validação cruzada de 5 folds sobre treino + validação. No teste, os 5 modelos são combinados pela média das probabilidades.
- **U-Net em validação cruzada:** experimento adicional, nos mesmos 5 folds do nnU-Net (seção 4.3).

### 3.6 Medidas de desempenho

Com $P$ = pixels previstos como lesão e $G$ = pixels do gabarito:

$$\text{DSC} = \frac{2\,|P \cap G|}{|P| + |G|} \qquad\qquad J = \frac{|P \cap G|}{|P \cup G|}$$

DSC e Jaccard vão de 0 (nada em comum) a 1 (idênticos) e são calculados por imagem, no tamanho da imagem limpa. Chamamos de **detecção** a proporção de imagens com $J > 0{,}5$. As diferenças entre métodos nas mesmas imagens são avaliadas pelo teste de Wilcoxon pareado.

## 4. Avaliação

### 4.1 Amostras de treino, validação e teste

| Parte | Pacientes | Imagens | Transvaginais | Transretais |
|---|---|---|---|---|
| Treino | 129 | 430 | 419 | 11 |
| Validação | 44 | 151 | 146 | 5 |
| Teste | 44 | 175 | 173 | 2 |
| **Total** | **217** | **756** | **738** | **18** |

A lista completa está em [`divisao.csv`](divisao.csv). Na validação cruzada, treino e validação são reunidos (173 pacientes, 581 imagens).

### 4.2 Resultados no teste

| Método | DSC | DSC mediano | Jaccard | Jaccard mediano | Detecção |
|---|---|---|---|---|---|
| Regra de limiar | 0,346 ± 0,156 | 0,335 | 0,220 ± 0,123 | 0,201 | 2,9% |
| U-Net | 0,836 ± 0,185 | 0,909 | 0,751 ± 0,212 | 0,832 | 88,0% |
| nnU-Net | **0,882 ± 0,136** | **0,936** | **0,810 ± 0,174** | **0,880** | **92,6%** |

Média ± desvio padrão por imagem.

- O nnU-Net superou a U-Net em 75% das imagens (diferença mediana de DSC de +0,019; Wilcoxon, p = 6,5 × 10⁻¹¹). O teste trata as imagens como independentes, embora uma paciente tenha várias.
- Imagens com DSC abaixo de 0,5: 12 na U-Net e 6 no nnU-Net.
- Na U-Net, as falhas ocorrem em lesões menores (área mediana de 5,5% da imagem, contra 12,7% nas demais).

![Comparação no teste](figuras/comparacao_modelos.png)

*DSC por imagem de teste. À direita, cada ponto acima da diagonal é uma imagem em que o nnU-Net foi melhor.*

![Exemplos no teste](figuras/exemplos_nnunet.png)

*Marcação do médico (esquerda) e previsão do nnU-Net (direita), no melhor caso, na mediana, no 1º quartil e no pior caso.*

### 4.3 Validação cruzada

DSC médio em cada fold:

| Fold | 1 | 2 | 3 | 4 | 5 | Média ± DP |
|---|---|---|---|---|---|---|
| U-Net | 0,589 | 0,685 | 0,559 | 0,834 | 0,849 | 0,703 ± 0,135 |
| nnU-Net | 0,866 | 0,835 | 0,808 | 0,809 | 0,849 | **0,833 ± 0,025** |

A U-Net ficou instável. Nos folds 1 a 3, a parada antecipada encerrou o treino entre as épocas 26 e 39, quando ele ainda oscilava muito. Os dois folds que treinaram por mais tempo chegaram perto de 0,84. Não chegamos a testar uma regra de parada corrigida, por limite de GPU. Além disso, na U-Net o próprio fold avaliado escolhe a época, o que torna a nota um pouco otimista.

No teste, a combinação dos 5 modelos da U-Net obteve DSC de 0,846 ± 0,170 e Jaccard de 0,761 ± 0,196, com detecção de 90,9%. Como três desses modelos treinaram pouco, o número não indica quanto a combinação renderia com todos completos.

## 5. Conclusão

A delimitação de lesões de ambas as redes foi muito superior à da rega de brilho. 
O nnU-Net teve o melhor resultado, mesmo com treino bastante reduzido. A comparação é entre dois protocolos completos (resolução, profundidade, aumento de dados e número de modelos mudam juntos), então não identifica a causa da vantagem.

**Limitações**

- Um único hospital, sem validação externa.
- Só imagens com lesão: os modelos delimitam uma lesão que se sabe existir e não servem para diagnóstico.
- Predomínio de endometriomas: os resultados não se estendem a outros tipos de lesão.
- Marcas do aparelho que restaram podem ter influenciado o resultado em certo grau.
- nnU-Net com poucas épocas e validação cruzada da U-Net incompleta.

**Trabalhos futuros:** avaliar em dados de outra instituição (incluindo exames sem lesão) para expandir o escopo do trabalho para diagnóstico também, remover as marcas restantes, comparar resoluções e criar uma visualização 2D das lesões.

## Como executar

Os treinos vêm **desligados**: o notebook refaz o pré-processamento e monta tabelas e gráficos a partir dos resultados salvos no repositório. Para treinar, mude para `True` a variável correspondente no começo do notebook (é preciso GPU).

| Variável | O que treina | Tempo numa GPU T4 |
|---|---|---|
| `TREINAR_UNET` | U-Net | cerca de 11 min |
| `TREINAR_NNUNET` | nnU-Net, 5 folds | cerca de 1,1 h |
| `TREINAR_UNET_CV` | U-Net, 5 folds | cerca de 1 h |

**No Google Colab:** clique em "Open in Colab" e, na primeira célula de código da seção 1 (dependências), descomente o bloco que começa em `REPO_URL`, para trazer os resultados salvos.

**Localmente:**

```bash
pip install -r requirements.txt
jupyter notebook segmentacao_endometriose.ipynb
```

Sem GPU e com os treinos desligados, a execução completa levou cerca de 13 minutos em um notebook comum. Os pesos dos modelos não estão no repositório; sem eles, a demonstração com uma imagem nova é pulada. O `nnunetv2` é instalado pelo notebook quando necessário.

## Estrutura do repositório

| Arquivo ou pasta | Conteúdo |
|---|---|
| `segmentacao_endometriose.ipynb` | Notebook principal |
| `divisao.csv`, `folds_nnunet.csv` | Divisão das imagens e folds |
| `resultado_*.csv` | DSC e Jaccard por imagem no teste (o da U-Net inclui a validação) |
| `validacao_cruzada_*.csv` | DSC e Jaccard por imagem em cada fold |
| `historico_treino*.csv` | Perda e métricas por época |
| `predicoes_*/` | Máscaras previstas no teste |
| `figuras/` | Figuras deste README |
| `exploracao/` | Notebooks exploratórios que deram origem ao principal |
| `requirements.txt` | Dependências |

## Referências

- Liu, J. et al. *Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions*. figshare, 2026. https://doi.org/10.6084/m9.figshare.31927908
- Ronneberger, O.; Fischer, P.; Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, 2015. https://doi.org/10.1007/978-3-319-24574-4_28
- Isensee, F. et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18, 2021. https://doi.org/10.1038/s41592-020-01008-z
- Tank, D. et al. Automatic uterus segmentation in transvaginal ultrasound using U-Net and nnU-Net. *PLOS ONE*, 20(11), 2025. https://doi.org/10.1371/journal.pone.0336237
- Podda, A. S. et al. Multi-scale deep learning ensemble for segmentation of endometriotic lesions. *Neural Computing and Applications*, 36, 2024. https://doi.org/10.1007/s00521-024-09828-2
- Zondervan, K. T.; Becker, C. M.; Missmer, S. A. Endometriosis. *New England Journal of Medicine*, 382, 2020. https://doi.org/10.1056/NEJMra1810764
- Telea, A. An Image Inpainting Technique Based on the Fast Marching Method. *Journal of Graphics Tools*, 9(1), 2004. https://doi.org/10.1080/10867651.2004.10487596
