import torch

# 토치가 GPU를 잡았는지 확인하기 - 버전, 장치 이름, 메모리

print('torch version: ', torch.__version__)

cuda_available = torch.cuda.is_available()
print('CUDA Availability: ', cuda_available)

gpu_count = torch.cuda.device_count()
print('Number of usable GPUs: ', gpu_count)

if cuda_available:
    device = torch.cuda.current_device()
    print('Currently using GPU device ID: ', device)
    print('Currently using GPU name: ', torch.cuda.get_device_name(device))
    print('GPU memory: ', torch.cuda.get_device_properties(device).total_memory / 1024**3, 'GB')
else:
    print('There is no GPU available')

print('CUDA version: ', torch.version.cuda)

cudnn_version = torch.backends.cudnn.version()
if cudnn_version is not None:
    print('cuDNN Version: ', cudnn_version)
else:
    print('There is no cuDNN')

'''
torch version:  2.15.0+cu132
CUDA Availability:  True
Number of usable GPUs:  1
Currently using GPU device ID:  0
Currently using GPU name:  NVIDIA GeForce RTX 4060 Laptop GPU
GPU memory:  7.99560546875 GB
CUDA version:  13.2
cuDNN Version:  92600
'''