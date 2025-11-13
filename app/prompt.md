actua como un experto en python y experto en LLM y manejo de manipulacion de imagenes y procesamiento de texto de imagenes

necesito una app que reciba una imagen que contiene tablas y texto, estas imagenes pueden estar danadas y poco legibles, tu tarea es mejorar esas imagenes, donde veas una tabla, agregarle bordes por row para que el ocr que le apliques pueda leer bien el texto y me lo retorne acomodado, ademas debe poder comprender el texto leido, puedes usar modelos livianos para hacer esta operacion.
asegura que las herramientas a usar sean open souce y no usen GPU

ejemplo:
lees una imagen con poca visibilidad, le aplicas una tecnica de mejora para detectar borders asi como el texto, para esto puedes usar  PaddleOCR para manipular el texto y que el texto sea legible y en orden

resultado:
json de datos en orden y con un 90 % de acertividad,