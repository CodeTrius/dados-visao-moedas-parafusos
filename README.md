# dados-visao-moedas-parafusos

Visão computacional para identificar moedas e parafusos.

Os notebooks estão sem saídas salvas. Para executar o treinamento, forneça o seu conjunto de imagens. Para inferência, configure o caminho do modelo ONNX.

## Executar a detecção no Android

Abra a [solução .NET MAUI](MoedaParafusoVision/MoedaParafusoVision.slnx) em um ambiente com .NET 10, a carga de trabalho MAUI para Android e um dispositivo com câmera. Selecione o dispositivo como destino, execute o aplicativo e permita acesso à câmera. O [modelo usado pelo aplicativo](MoedaParafusoVision/MoedaParafusoVision/Resources/Raw/best.onnx) está em Resources/Raw; a cópia [best.onnx](best.onnx) na raiz tem o mesmo conteúdo.

## Treinamento

O [notebook de cinco classes](Treino_Moedas_5classes.ipynb) registra o treinamento. Para repeti-lo, ajuste os caminhos das imagens e anotações ao seu ambiente. A inferência pelo aplicativo usa o modelo já exportado.
