# ECO Vida - Projeto completo

Este repositório contém um backend (FastAPI) para inferência com YOLOv8, um frontend simples (React) e scripts de treinamento.

## Estrutura

- backend/app: FastAPI app (coloque seu modelo em backend/models/best.pt)
- frontend: template React (vite/cra) com componente de câmera
- training: scripts e data.yaml para treinar com ultralytics YOLOv8

## Como rodar

### Backend (local, CPU)
```bash
cd backend/app
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
# coloque seu modelo em ../models/best.pt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend
Este frontend é um template. Para rodar localmente com Vite ou Create React App, copie a pasta `frontend/src` para seu projeto React e instale as dependências.

### Treinamento
```bash
cd training
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# coloque suas imagens/anotações em training/data/images and labels
python train.py
```

## Observações
- Para GPU, instale as versões compatíveis do PyTorch/CUDA.
- Ajuste caminhos e variáveis conforme necessário.
#
