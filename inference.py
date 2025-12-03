from ultralytics import YOLO
from pathlib import Path

# ===== CONFIGURAÇÕES BÁSICAS =====
# Caminho para o arquivo de pesos treinado
WEIGHTS_PATH = "runs/detect/train/weights/best.pt"  # ajuste se necessário

# Fonte de entrada:
# - imagem: "data/imagens/teste.jpg"
# - pasta de imagens: "data/imagens/"
# - vídeo: "data/videos/video.mp4"
# - webcam: 0
SOURCE = "data/imagens/"  # ajuste para o que você quiser testar

# Diretório onde os resultados serão salvos
SAVE_DIR = "runs/inference"

# Limite mínimo de confiança para exibir detecções
CONF_THRESHOLD = 0.5

# Dispositivo: "cpu" ou "cuda" (se o Codespace tiver GPU)
DEVICE = "cpu"


def main():
    # Verifica se o arquivo de pesos existe
    weights_path = Path(WEIGHTS_PATH)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Arquivo de pesos não encontrado em: {weights_path.resolve()}"
        )

    print(f"🔹 Carregando modelo: {weights_path}")
    model = YOLO(str(weights_path))

    print(f"🔹 Rodando inferência em: {SOURCE}")
    print(f"🔹 Salvando resultados em: {SAVE_DIR}")

    # A chamada abaixo já:
    # - roda a inferência
    # - salva as imagens/vídeos anotados em SAVE_DIR
    results = model.predict(
        source=SOURCE,
        conf=CONF_THRESHOLD,
        device=DEVICE,
        save=True,
        project=SAVE_DIR,  # pasta base
        name="exp",        # subpasta (runs/inference/exp)
        exist_ok=True      # não criar exp2, exp3... se já existir
    )

    # (Opcional) imprimir um resumo no terminal
    for i, r in enumerate(results):
        print(f"\n🖼 Resultado {i}:")
        print(f"  - Arquivo de entrada: {r.path}")
        print(f"  - Número de detecções: {len(r.boxes)}")
        if len(r.boxes) > 0:
            print("  - Classes detectadas:", r.boxes.cls.tolist())


if __name__ == "__main__":
    main()
