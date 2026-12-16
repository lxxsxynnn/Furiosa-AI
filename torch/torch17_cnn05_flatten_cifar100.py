import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import CIFAR100

# import warnings
# warnings.filterwarnings('ignore')
##################### 랜덤 고정 #####################
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
####################################################

# CNN - CIFAR100, 입력 채널 3에 클래스 100개
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
from torchvision.transforms import Compose, ToTensor, Lambda, Resize
transf = Compose([
    Resize(56),     # (32, 32) -> (56, 56)    => 이미지 크기 키우기
    ToTensor(),
    # Lambda(lambda x : x.view(-1))
])

# ToTensor()
# - 이미지 형태: (56, 56, 3) -> (3, 56, 56)
# - 자료형: uint8 -> float32
# - 픽셀 범위: 0~255 -> 0~1

path = './_data/torch/'
train_dataset = CIFAR100(path, train=True, download=True, transform=transf)
test_dataset = CIFAR100(path, train=False, download=True, transform=transf)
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
            nn.Conv2d(num_features, 64, kernel_size=(3, 3), stride=1),  # (b, 3, 56, 56) -> (b, 64, 54, 54)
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
            nn.Linear(16 * 5 * 5, 128),  # (400, 128)
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(128, 100)   # CIFAR100은 클래스가 100개

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.flatten(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(3).to(DEVICE)   # torch에서는 channel만 input으로 넣음  나머지는 알아서 맞춰줌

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
print("Final loss: ", loss) # Final loss:  3.467245878883825
print("Final acc: ", acc)   # Final acc:  tensor(0.1805, device='cuda:0')