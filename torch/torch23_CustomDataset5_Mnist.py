import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader, Dataset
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

# 커스텀 데이터셋 - MNIST를 TensorDataset 대신 커스텀 Dataset으로 묶기
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, ', using device: ', DEVICE)

# 1. 데이터
path = './_data/torch/'
train_dataset = MNIST(path, train=True, download=True)
test_dataset = MNIST(path, train=False, download=True)

image, label = train_dataset[59999]

x_train, y_train = train_dataset.data/255., train_dataset.targets
x_test, y_test = test_dataset.data/255., test_dataset.targets

x_train = x_train.unsqueeze(1)  # (60000, 28, 28) -> (60000, 1, 28, 28)   => Conv2d에 넣을 채널 축
x_test = x_test.unsqueeze(1)
y_train = y_train.long()    # CrossEntropyLoss는 정답을 long으로 받음
y_test = y_test.long()
print(x_train.shape, x_test.size())     # torch.Size([60000, 1, 28, 28]) torch.Size([10000, 1, 28, 28])
print(y_train.dtype, y_test.dtype)      # torch.int64 torch.int64

# 01. x y 합치기
# train_dset = TensorDataset(x_train, y_train)
# test_dset = TensorDataset(x_test, y_test)
class MyDataset(Dataset):   # TensorDataset 자리를 커스텀 데이터셋으로
    def __init__(self, x, y):
        super().__init__()
        self.x = x
        self.y = y
        # self.x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1, 28, 28)
        # self.y = torch.tensor(y, dtype=torch.long)
        # 위에서 텐서로 만들어 뒀으므로 여기서는 받아만 둠

    def __len__(self):      # 필수, 전체 데이터 개수 반환
        return len(self.x)

    def __getitem__(self, index):   # 필수, 개별 샘플 반환
        return self.x[index], self.y[index]

train_set = MyDataset(x_train, y_train)
test_set = MyDataset(x_test, y_test)

# 02. batch 적용
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

# 03. 확인
for xb, yb in train_loader:
    print(xb.shape, xb.dtype)   # torch.Size([32, 1, 28, 28]) torch.float32
    print(yb.size(), yb.dtype)  # torch.Size([32]) torch.int64
    break

exit()
# 2. 모델 구성
class CNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(CNN, self).__init__()

        # model.add(Conv2D(64, (3, 3), input_shape=(28, 28, 1)))
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size=(3, 3), stride=1),  # (b, 1, 28, 28) -> (b, 64, 26, 26)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=2),  # (b, 64, 13, 13)
            nn.Dropout(0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=(3, 3), stride=1),    # (b, 64, 13, 13) -> (b, 32, 11, 11)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),   # (b, 32, 5, 5)   # stride 기본값 = kernel_size
            nn.Dropout(0.2)
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=(3, 3), stride=1),    # (b, 16, 3, 3)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),   # (b, 16, 1, 1)
            nn.Dropout(0.2)
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16 * 1 * 1, 32),  # (16, 32)   => Resize 없이 28에서 시작해 1까지 줄어듦
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(16, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = x.view(x.shape[0], -1)  # Flatten
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)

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
