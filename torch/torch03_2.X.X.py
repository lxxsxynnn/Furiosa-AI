import torch
import torch.nn as nn

# 기본 장치 지정하기 - torch.set_default_device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Pytorch 2.0부터 사용 가능
torch.set_default_device(device)

# 1. 데이터
x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

# 2. 모델 구성
model = nn.Linear(1, 1)     # y = wx + b

hypothesis = model(x)

print(x.device)
print(y.device)
print(hypothesis.device)