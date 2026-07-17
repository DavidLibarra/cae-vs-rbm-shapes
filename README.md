# CAE vs RBM: Comparación de Autoencoders para Representación de Formas

Proyecto que compara dos enfoques de aprendizaje no supervisado para aprender representaciones latentes de imágenes de formas (28×28 píxeles, escala de grises):

- **CAE (Convolutional Autoencoder):** autoencoder convolucional clásico, entrenado por retropropagación minimizando el error de reconstrucción (MSE).
- **RBM (Restricted Boltzmann Machine):** máquina de Boltzmann restringida binaria, entrenada mediante **Contrastive Divergence (CD-1)**, optimizando la energía libre del modelo.

Ambos modelos se entrenan sobre el mismo dataset y se comparan en términos de curva de aprendizaje, calidad de reconstrucción y estructura del espacio latente (visualizado con PCA).

## Dataset

`shapes_data.npy` — arreglo de NumPy con **5000 imágenes** de formas geométricas, en escala de grises, tamaño 28×28 (forma `(5000, 1, 28, 28)`, valores normalizados entre 0 y 1). Se incluye en este repositorio por su tamaño reducido (~15 MB).

## Arquitecturas

**CAE**
- Encoder: 2 bloques `Conv2D + ReLU + MaxPool2D` → capa densa a un espacio latente de **32 dimensiones**.
- Decoder: capa densa + 2 bloques `ConvTranspose2D` con activación `Sigmoid` final.
- ~27,425 parámetros.

**RBM**
- 784 unidades visibles (píxeles) ↔ 256 unidades ocultas (espacio latente).
- Entrenamiento por **Contrastive Divergence-1 (CD-1)**.
- ~203,264 parámetros.

## Requisitos

```bash
pip install -r requirements.txt
```

## Uso

```bash
python cae_vs_rbm.py
```

El script:
1. Carga y divide el dataset en entrenamiento (85%) y validación (15%).
2. Entrena el CAE durante 30 épocas, registrando pérdida de entrenamiento y validación.
3. Entrena la RBM durante 30 épocas con el mismo esquema de evaluación.
4. Guarda las curvas de pérdida (`cae_train.npy`, `cae_val.npy`, `rbm_train.npy`, `rbm_val.npy`).
5. Genera 4 figuras comparativas:
   - `fig1_curvas_aprendizaje.png` — curvas de entrenamiento/validación de cada modelo.
   - `fig2_mse_comparativo.png` — MSE de ambos modelos en un mismo eje.
   - `fig3_reconstrucciones.png` — comparación visual: original vs reconstrucción CAE vs reconstrucción RBM.
   - `fig4_espacios_latentes.png` — proyección PCA 2D del espacio latente de cada modelo.
6. Imprime una tabla resumen con las métricas finales de ambos modelos.

## Tecnologías

- Python
- PyTorch
- NumPy
- scikit-learn (PCA)
- Matplotlib

## Licencia

MIT (puedes reemplazar esta sección si prefieres otra licencia).
