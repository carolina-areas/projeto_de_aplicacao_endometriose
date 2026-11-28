# Segmentação de região 

## Instruções para execução do trabalho
Rodar o notebook [02_analise_dataset.ipynb](/02_analise_dataset.ipynb) para gerar a pasta /dataset com imagens de ultrassom com lesões típicas de endometriose e a tabela [tabela_descritiva.csv](/tabela_descritiva.csv).

Rodar o notebook [05_separar_pacientes.ipynb](/05_separar_pacientes.ipynb) para separar os dados da tabela_descritiva.csv entre treino, validação e teste, garantindo que não haja overlap de pacientes em diferentes seções para evitar viés.


## Próximos passos:
1. Explicação sobre o dataset utilizado e a técnica de registro dele
2. Estudo sobre as técnicas aplicadas em pesquisas similares como [Automatic uterus segmentation in transvaginal ultrasound using U-Net and nnU-Net](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0336237) e [Augmenting endometriosis analysis from ultrasound data with deep learning](https://arxiv.org/pdf/2302.09621).
3. Escolha de modelos de Deep Learning para segmentação de região com lesão. 
Uma boa escolha parece:
    - U-Net e nnU-Net (popular atualmente),
    - TransUNet (une transformers e CNN) e 
    - MedSAM. 
4. Uso de técnicas auxiliares interessantes são Local Phase Enhancement e Grad-CAM.
5. Estudo sobre early stopping para poupar recursos
6. Avaliação por DSC e JACCARD