import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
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

# torchvision 데이터셋 - MNIST를 받아 255로 나누고 784로 펴서 DNN에 넣기
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
path = './_data/torch/'
train_dataset = MNIST(path, train=True, download=True)
test_dataset = MNIST(path, train=False, download=True)

print(train_dataset)
'''
Dataset MNIST
    Number of datapoints: 60000
    Root location: ./_data/torch/
    Split: Train
'''
print(type(train_dataset))  # <class 'torchvision.datasets.mnist.MNIST'>
print(train_dataset[0])     # (<PIL.Image.Image image mode=L size=28x28 at 0x7E9323C1BE90>, 5)

image, label = train_dataset[59999]
print(image)    # <PIL.Image.Image image mode=L size=28x28 at 0x7C68B4339910>
print(label)    # 8
print(np.array(image))
print(np.array(image).shape)    # (28, 28)

x_train, y_train = train_dataset.data/255., train_dataset.targets
x_test, y_test = test_dataset.data/255., test_dataset.targets
# print(x_train)  # tensor([[[0, 0, 0,  ..., 0, 0, 0], ... , [0, 0, 0,  ..., 0, 0, 0]]], dtype=torch.uint8)
# print(y_train)  # tensor([5, 0, 4,  ..., 5, 6, 8])
print(x_train.shape, y_train.shape) # torch.Size([60000, 28, 28]) torch.Size([60000])
print(np.min(x_train.numpy()), np.max(x_train.numpy()))     # 0.0 1.0

#### DNN에 넣기 위해 (28, 28) -> (784,)로 reshape ####
x_train = x_train.reshape(-1, 784)
x_test = x_test.view(-1, 784)
print(x_train.shape)    # torch.Size([60000, 784])
print(x_test.shape)     # torch.Size([10000, 784])

# 01. x y 합치기
train_dset = TensorDataset(x_train, y_train)
test_dset = TensorDataset(x_test, y_test)

# 02. batch 적용
train_loader = DataLoader(train_dset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dset, batch_size=32, shuffle=True)

# 2. 모델 구성
class DNN(nn.Module):
    def __init__(self, num_features):
        # super.__init__()
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU()
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(32, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = DNN(784).to(DEVICE)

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
    
            optimizer.zero_grad()
    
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
print("Final loss: ", loss) # Final loss:  0.5168926169316228
print("Final acc: ", acc)   # Final acc:  tensor(0.8459, device='cuda:0')