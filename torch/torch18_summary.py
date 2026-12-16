import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST

# import warnings
# warnings.filterwarnings('ignore')
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# 모델 레이어 구성 확인 해보기
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
from torchvision.transforms import Compose, ToTensor, Lambda, Resize
transf = Compose([
    Resize(56),     # (28, 28) -> (56, 56)    => 이미지 크기 키우기
    ToTensor(),
    # Lambda(lambda x : x.view(-1))
])

# ToTensor()
# - 이미지 형태: (56, 56) -> (1, 56, 56)
# - 자료형: uint8 -> float32
# - 픽셀 범위: 0~255 -> 0~1

path = './_data/torch/'
train_dataset = MNIST(path, train=True, download=True, transform=transf)
test_dataset = MNIST(path, train=False, download=True, transform=transf)
# torchvision 외에서 가져온 데이터는 직접 변형해줘야 함

# batch 적용
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

# 2. 모델 구성
class CNN(nn.Module):
    def __init__(self, num_features):
        # super.__init__()
        super(CNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size=(3, 3), stride=1),  # (b, 1, 56, 56) -> (b, 64, 54, 54)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=2),  # (b, 64, 27, 27)
            nn.Dropout(0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=(3, 3), stride=1),    # (b, 64, 27, 27) -> (b, 32, 25, 25)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=2),  # (b, 32, 12, 12)
            nn.Dropout(0.2)
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=(3, 3), stride=1),    # (n, 16, 10, 10)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=2),  # (n, 16, 5, 5)
            nn.Dropout(0.2)
        )
        self.flatten = nn.Flatten()
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16 * 5 * 5, 32),  # (400, 32)
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(16, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.flatten(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)   # torch에서는 channel만 input으로 넣음  나머지는 알아서 맞춰줌

# model.summary()
print(model)
'''
CNN(
  (hidden_layer1): Sequential(
    (0): Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1))
    (1): ReLU()
    (2): MaxPool2d(kernel_size=(2, 2), stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Dropout(p=0.2, inplace=False)
  )
  (hidden_layer2): Sequential(
    (0): Conv2d(64, 32, kernel_size=(3, 3), stride=(1, 1))
    (1): ReLU()
    (2): MaxPool2d(kernel_size=(2, 2), stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Dropout(p=0.2, inplace=False)
  )
  (hidden_layer3): Sequential(
    (0): Conv2d(32, 16, kernel_size=(3, 3), stride=(1, 1))
    (1): ReLU()
    (2): MaxPool2d(kernel_size=(2, 2), stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Dropout(p=0.2, inplace=False)
  )
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (hidden_layer4): Sequential(
    (0): Linear(in_features=400, out_features=32, bias=True)
    (1): ReLU()
    (2): Dropout(p=0.2, inplace=False)
  )
  (hidden_layer5): Sequential(
    (0): Linear(in_features=32, out_features=16, bias=True)
    (1): ReLU()
  )
  (output_layer): Linear(in_features=16, out_features=10, bias=True)
)
'''

# pip install torchinfo
from torchinfo import summary
# summary(model)
'''
=================================================================
Layer (type:depth-idx)                   Param #
=================================================================
CNN                                      --
├─Sequential: 1-1                        --
│    └─Conv2d: 2-1                       640
│    └─ReLU: 2-2                         --
│    └─MaxPool2d: 2-3                    --
│    └─Dropout: 2-4                      --
├─Sequential: 1-2                        --
│    └─Conv2d: 2-5                       18,464
│    └─ReLU: 2-6                         --
│    └─MaxPool2d: 2-7                    --
│    └─Dropout: 2-8                      --
├─Sequential: 1-3                        --
│    └─Conv2d: 2-9                       4,624
│    └─ReLU: 2-10                        --
│    └─MaxPool2d: 2-11                   --
│    └─Dropout: 2-12                     --
├─Flatten: 1-4                           --
├─Sequential: 1-5                        --
│    └─Linear: 2-13                      12,832
│    └─ReLU: 2-14                        --
│    └─Dropout: 2-15                     --
├─Sequential: 1-6                        --
│    └─Linear: 2-16                      528
│    └─ReLU: 2-17                        --
├─Linear: 1-7                            170
=================================================================
Total params: 37,258
Trainable params: 37,258
Non-trainable params: 0
=================================================================
'''

summary(model, (32, 1, 56, 56))
'''
==========================================================================================
Layer (type:depth-idx)                   Output Shape              Param #
==========================================================================================
CNN                                      [32, 10]                  --
├─Sequential: 1-1                        [32, 64, 27, 27]          --
│    └─Conv2d: 2-1                       [32, 64, 54, 54]          640
│    └─ReLU: 2-2                         [32, 64, 54, 54]          --
│    └─MaxPool2d: 2-3                    [32, 64, 27, 27]          --
│    └─Dropout: 2-4                      [32, 64, 27, 27]          --
├─Sequential: 1-2                        [32, 32, 12, 12]          --
│    └─Conv2d: 2-5                       [32, 32, 25, 25]          18,464
│    └─ReLU: 2-6                         [32, 32, 25, 25]          --
│    └─MaxPool2d: 2-7                    [32, 32, 12, 12]          --
│    └─Dropout: 2-8                      [32, 32, 12, 12]          --
├─Sequential: 1-3                        [32, 16, 5, 5]            --
│    └─Conv2d: 2-9                       [32, 16, 10, 10]          4,624
│    └─ReLU: 2-10                        [32, 16, 10, 10]          --
│    └─MaxPool2d: 2-11                   [32, 16, 5, 5]            --
│    └─Dropout: 2-12                     [32, 16, 5, 5]            --
├─Flatten: 1-4                           [32, 400]                 --
├─Sequential: 1-5                        [32, 32]                  --
│    └─Linear: 2-13                      [32, 32]                  12,832
│    └─ReLU: 2-14                        [32, 32]                  --
│    └─Dropout: 2-15                     [32, 32]                  --
├─Sequential: 1-6                        [32, 16]                  --
│    └─Linear: 2-16                      [32, 16]                  528
│    └─ReLU: 2-17                        [32, 16]                  --
├─Linear: 1-7                            [32, 10]                  170
==========================================================================================
Total params: 37,258
Trainable params: 37,258
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 444.23
==========================================================================================
Input size (MB): 0.40
Forward/backward pass size (MB): 53.32
Params size (MB): 0.15
Estimated Total Size (MB): 53.87
==========================================================================================
'''

exit()

# 3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)   # 0.0001


def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()

        y_predict = torch.argmax(hypothesis, axis=1)
        acc = (y_predict == y_batch).float().mean()

        epoch_loss += loss.item()
        epoch_acc += acc

    return epoch_loss / len(loader), epoch_acc / len(loader)

def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
         for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
    
            hypothesis = model(x_batch)
            loss = criterion(hypothesis, y_batch)
    
            y_predict = torch.argmax(hypothesis, axis=1)
            acc = (y_predict == y_batch).float().mean()
    
            epoch_loss += loss.item()
            epoch_acc += acc
        
    return epoch_loss / len(loader), epoch_acc / len(loader)

EPOCH = 10

for epoch in range(1, EPOCH + 1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss: {loss:.4f}, acc: {acc:.3f}, \
val_loss: {val_loss:.4f}, val_acc: {val_acc:.3f}')

# 4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)
print("================================================")
print("Final loss: ", loss)
print("Final acc: ", acc)