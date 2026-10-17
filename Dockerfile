FROM python:3.11-slim
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy scipy pandas openpyxl scikit-image scikit-learn \
    opencv-python-headless h5py kornia matplotlib Pillow tqdm psutil gputil wandb
WORKDIR /app